# Relative-distance experiment (CSCI 567 project)

Tests whether the paper's growth of raw ||dh|| across layers survives scale-free
metrics (relative distance, cosine distance, within/different-meaning ratio).

The paper's code is NOT modified. `dump_hidden_states.py` imports
`code/experimental_verifications/why_prompt_sensitivity.py` and reuses its prompt
building, tokenization and `saliency()`, then saves the per-layer last-token hidden
states. `analyze_relative_distance.py` computes all metrics offline from the dumps
(`plots.py` draws the figure).

## Setup (from the repo root)
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    # gated models (Llama) need:  huggingface-cli login

## Stage 1: dump (paper's forward/backward pass, ~12 passes per question)
Needs a GPU for anything bigger than a toy model.

    python code/relative_distance/dump_hidden_states.py \
        --model_name_or_path Qwen/Qwen1.5-0.5B --dataset ARC_Challenge --max_questions 200

Writes results/relative_distance/<model>/<dataset>/dumps/q*.pt (resumable) and metadata.json.
Runs in float32 by default (`--dtype`): newer `transformers` loads the checkpoint dtype
(bf16 for Qwen), which the paper's `.numpy()` calls cannot handle. The script refuses to
resume a folder that was dumped with a different dtype.
Disk: about 12 * (layers+1) * hidden_dim * 4 bytes per question (about 1.2 MB for Qwen1.5-0.5B).

## Stage 2: analyze (CPU only, seconds)
    python code/relative_distance/analyze_relative_distance.py \
        --dump_dir results/relative_distance/Qwen__Qwen1.5-0.5B/ARC_Challenge/dumps \
        [--paper_results path/to/the paper's ARC_Challenge_result.jsonl]

Writes analysis/summary.csv and analysis/metrics.png next to the dumps.

## Report figure (all models)
    python code/relative_distance/make_report_figure.py \
        --results_dir results/relative_distance --out_dir results/relative_distance/figures

Reads the `summary.csv` of Qwen1.5-0.5B, Pythia-410M and GPT-2 (ARC Challenge) and writes
`fig_relative_distance.pdf/png`.

## What is in the repo
`results/relative_distance/<model>/<dataset>/` keeps `analysis/summary.csv`, `analysis/metrics.png`
and `metadata.json`. The dumps themselves (about 240 MB per model) are not committed; recreate
them with Stage 1. Logs are not committed either.

## Sanity check against the paper
Run the paper's own script on the same model/dataset (in float32), then pass its
`results/data_results/real_dataset/<model>/<dataset>_result.jsonl` as `--paper_results`.
Expect "[check] PASS" (relative error < 1e-2; CPU vs GPU can differ slightly).

## Things to keep in mind
- Layer index 0 is the embedding output; the last index is after the final norm in
  most HF models, so it jumps. Both are marked/flagged in the plot.
- Pair convention matches the paper: for templates i<j, delta = h_i - h_j, and
  `rel0` divides by ||h_i||. `relsym` uses the mean of both norms.
- Pairs are split by "same last token" vs "different last token". At layer 0 the hidden
  state is only the token embedding, so different-last-token pairs start far apart.
- The within / different-meaning ratio is reported twice. Group `all` uses every pair and
  is confounded (different-meaning pairs always share a template and last token).
  Group `same_last_token` is the matched version: both sides use only prompts that end in
  the same token, so both start at distance 0. It averages 5 random question pairings.
  Layer 0 is NaN there (0 / 0).
