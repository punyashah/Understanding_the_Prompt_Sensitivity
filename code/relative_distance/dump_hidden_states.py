"""Stage 1: dump last-token hidden states (every layer) for every prompt.

This reuses the paper's own code path by importing
code/experimental_verifications/why_prompt_sensitivity.py UNCHANGED, so prompt
building, tokenization, the "prefix without the answer token" convention and
saliency() are exactly the paper's. The only thing we add is saving to disk.

Run from anywhere; the script chdir()s to the repo root because the paper's
code uses relative paths (input/...).

Output (per question, one file): <out_dir>/q0000.pt with
    question_id, prompt_keys[T],
    hidden      [T, L+1, D]  float32  last-prefix-token hidden state per layer
    grad_norms  [T, L+1]     float32  ||d log p(y) / d h|| per layer (paper's grads_norms)
    log_prob    [T]
    last_token_id [T], seq_len [T]
and <out_dir>/metadata.json.
"""
import argparse
import importlib.util
import json
import os
import time

import huggingface_hub
import torch
from tqdm import tqdm

# The paper's script calls login(token="") at import time; neutralize it.
huggingface_hub.login = lambda *a, **k: None

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PAPER = os.path.join(REPO, "code", "experimental_verifications", "why_prompt_sensitivity.py")


def load_paper():
    spec = importlib.util.spec_from_file_location("paper_wps", PAPER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def force_dtype(dtype_name):
    """Pin the dtype the paper's load_model() uses, without editing the paper's code.

    transformers >= 5 loads checkpoints in their stored dtype (bf16 for Qwen) unless told
    otherwise, while older versions loaded fp32. The paper's script calls .numpy() on
    tensors (fails for bf16) and the authors' numbers were almost certainly fp32."""
    import transformers
    if dtype_name == "auto":
        return
    dt = getattr(torch, dtype_name)
    ver = tuple(int(x) for x in transformers.__version__.split(".")[:2])
    key = "dtype" if ver >= (4, 56) else "torch_dtype"
    orig = transformers.AutoModelForCausalLM.from_pretrained

    def patched(*a, **k):
        k.setdefault(key, dt)
        return orig(*a, **k)

    transformers.AutoModelForCausalLM.from_pretrained = patched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name_or_path", default="Qwen/Qwen1.5-0.5B")
    ap.add_argument("--dataset", default="OpenBookQA",
                    choices=["ARC_Challenge", "CommonSenseQA", "MMLU", "OpenBookQA"])
    ap.add_argument("--cache_path",
                    default=os.environ.get("HF_HUB_CACHE") or os.path.expanduser("~/.cache/huggingface/hub"))
    ap.add_argument("--max_questions", type=int, default=None,
                    help="only the first N questions of data_500.jsonl (default: all 500)")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16", "auto"],
                    help="model dtype (default float32, like the paper's original setup)")
    args = ap.parse_args()

    os.chdir(REPO)
    paper = load_paper()
    paper.args = args  # paper.create_eval_data reads a global named `args`

    tag = args.model_name_or_path.strip("/").replace("/", "__")
    out_dir = args.out_dir or os.path.join(REPO, "results", "relative_distance", tag, args.dataset, "dumps")
    os.makedirs(out_dir, exist_ok=True)

    eval_data_list = paper.create_eval_data(args.dataset)
    if args.max_questions is not None:
        eval_data_list = eval_data_list[: args.max_questions]

    force_dtype(args.dtype)
    model, tokenizer = paper.load_model(args)
    param_dtype = str(next(model.parameters()).dtype)
    print("model dtype:", param_dtype, "| device:", paper.device)
    meta_path = os.path.join(os.path.dirname(out_dir), "metadata.json")
    if os.path.exists(meta_path):
        old = json.load(open(meta_path)).get("dtype")
        if old != param_dtype:
            raise SystemExit(f"{meta_path} says the existing dumps used dtype={old}, but this run uses "
                             f"{param_dtype}. Move the old results directory aside (mv) so dtypes are not mixed.")

    meta_written = False
    t0 = time.time()
    for qi, ed in enumerate(tqdm(eval_data_list)):
        path = os.path.join(out_dir, f"q{qi:04d}.pt")
        if os.path.exists(path):  # resume support
            continue
        prompt_list = ed["prompt_list"]
        if not prompt_list:  # paper skips questions with the wrong number of choices
            continue

        hidden, gnorms, logp, last_tok, seq_len = [], [], [], [], []
        for item in prompt_list:
            r = paper.calculate_gradient(model, tokenizer, item["prompt"])
            hidden.append(torch.stack(r["hidden_states"]).float().cpu())            # [L+1, D]
            gnorms.append(torch.tensor([float(x) for x in r["grads_norms"]]))        # [L+1]
            logp.append(float(r["log_prob"]))
            ids = r["input_ids"]                                                    # prompt incl. answer token
            last_tok.append(int(ids[-2]))                                           # last PREFIX token (h is taken here)
            seq_len.append(int(ids.shape[0]) - 1)

        torch.save({
            "question_id": ed["question_id"],
            "prompt_keys": [it["prompt_key"] for it in prompt_list],
            "hidden": torch.stack(hidden),
            "grad_norms": torch.stack(gnorms),
            "log_prob": torch.tensor(logp),
            "last_token_id": torch.tensor(last_tok),
            "seq_len": torch.tensor(seq_len),
        }, path)

        if not meta_written:
            toks = {int(t): tokenizer.convert_ids_to_tokens(int(t)) for t in set(last_tok)}
            json.dump({
                "model": args.model_name_or_path,
                "dataset": args.dataset,
                "device": str(paper.device),
                "dtype": param_dtype,
                "num_hidden_state_entries": int(hidden[0].shape[0]),
                "hidden_dim": int(hidden[0].shape[1]),
                "note_layer_index": "index 0 = embedding output; last index = output of final block "
                                    "(post final norm in most HF architectures)",
                "note_token_position": "last token of the prompt prefix (answer token removed), "
                                       "i.e. the position that predicts the answer",
                "pair_convention": "paper: for i<j in template order, delta = h_i - h_j, grad taken from i",
                "example_last_tokens": toks,
                "max_questions": args.max_questions,
            }, open(os.path.join(os.path.dirname(out_dir), "metadata.json"), "w"), indent=2)
            meta_written = True

    print(f"done in {time.time() - t0:.0f}s -> {out_dir}")


if __name__ == "__main__":
    main()
