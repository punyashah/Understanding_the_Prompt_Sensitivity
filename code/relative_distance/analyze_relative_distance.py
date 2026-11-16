"""Stage 2: compute scale-free distances from the dumped hidden states.

Metrics, per layer, averaged over the 66 template pairs of each question, then
mean + bootstrap 95% CI over questions:
  raw        ||h_i - h_j||                      (the paper's quantity)
  rel0       ||h_i - h_j|| / ||h_i||            (paper's pair convention: i is the earlier template)
  relsym     ||h_i - h_j|| / mean(||h_i||, ||h_j||)
  cos        1 - cos(h_i, h_j)
  hnorm      ||h_i||
  gradnorm   ||grad_i||                          (from the paper's code)
  upper      ||grad_i|| * ||h_i - h_j||          (paper's upper bound, their Fig 2b)
  ratio      within-meaning raw distance / different-meaning raw distance, as a ratio of
             means over questions. "Within" = two templates of the same question;
             "different meaning" = the same template on two different questions.

Pairs are split by whether the two prompts end in the same last token, because at layer 0
the hidden state is just the token embedding, so pairs with different last tokens start
far apart regardless of any "dispersion".

The ratio is reported twice:
  group "all"              every template pair vs. every same-template question pair
  group "same_last_token"  matched: only pairs whose two prompts end in the same token,
                           on both sides, so both start at distance 0 at layer 0

--paper_results points at the paper's own why_prompt_sensitivity.py output jsonl and
checks that our recomputed raw ||dh|| and grad norms match it.
"""
import argparse
import csv
import glob
import json
import os
import warnings

import numpy as np
import torch

from plots import PAIR_GROUPS, RATIO, plot_summary

PAIR_METRICS = ["raw", "rel0", "relsym", "cos", "upper"]
MATCHED_SHIFTS = 5  # number of different-question pairings averaged for the matched ratio


# ----------------------------------------------------------------------------- loading
def load_dumps(dump_dir):
    """Load every q*.pt dump. Returns (template keys, question ids, H, G, LAST) with
    H [Q,T,L1,D], G [Q,T,L1], LAST [Q,T] (last-token id of each prompt)."""
    files = sorted(glob.glob(os.path.join(dump_dir, "q*.pt")))
    if not files:
        raise SystemExit(f"no dumps found in {dump_dir}")
    items = [torch.load(f, map_location="cpu") for f in files]
    keys0 = items[0]["prompt_keys"]
    items = [it for it in items if it["prompt_keys"] == keys0]  # same templates, same order
    H = np.stack([it["hidden"].numpy() for it in items])
    G = np.stack([it["grad_norms"].numpy() for it in items])
    LAST = np.stack([it["last_token_id"].numpy() for it in items])
    qids = [it["question_id"] for it in items]
    return keys0, qids, H, G, LAST


# ------------------------------------------------------------------- per-pair metrics
def pair_metrics(H, G, LAST):
    """All template pairs (i < j) per question. Returns (pairs, norms, metrics, same_last)
    with metrics[name] of shape [Q,P,L1] and same_last [Q,P] (same last token?)."""
    Q, T, L1, D = H.shape
    norms = np.linalg.norm(H, axis=-1).astype(np.float64)       # [Q,T,L1]
    pairs = [(i, j) for i in range(T) for j in range(i + 1, T)]
    out = {k: np.empty((Q, len(pairs), L1)) for k in PAIR_METRICS}
    same_last = np.empty((Q, len(pairs)), dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        for p, (i, j) in enumerate(pairs):
            raw = np.linalg.norm(H[:, i] - H[:, j], axis=-1).astype(np.float64)
            out["raw"][:, p] = raw
            out["rel0"][:, p] = raw / norms[:, i]
            out["relsym"][:, p] = raw / (0.5 * (norms[:, i] + norms[:, j]))
            dot = (H[:, i].astype(np.float64) * H[:, j]).sum(-1)
            out["cos"][:, p] = 1.0 - dot / (norms[:, i] * norms[:, j])
            out["upper"][:, p] = G[:, i] * raw
            same_last[:, p] = LAST[:, i] == LAST[:, j]
    return pairs, norms, out, same_last


def per_question_mean(x, mask):
    """x [Q,P,L1], mask [Q,P] -> [Q,L1] mean over masked pairs (nan if none)."""
    n = mask.sum(1)[:, None]
    s = np.where(mask[..., None], x, 0.0).sum(1)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan)


# ------------------------------------------------------------------------- bootstrap
def boot_ci(per_q, B, rng):
    """Mean and bootstrap 95% CI over questions of per_q [Q,L1]; non-finite questions dropped."""
    per_q = per_q[np.isfinite(per_q).all(axis=1)]
    if len(per_q) == 0:
        n = per_q.shape[1]
        return np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    mean = per_q.mean(0)
    idx = rng.integers(0, len(per_q), (B, len(per_q)))
    lo, hi = np.percentile(per_q[idx].mean(1), [2.5, 97.5], axis=0)
    return mean, lo, hi


def boot_ratio(within, between, B, rng):
    """Ratio of means over questions, with bootstrap CI.

    A per-question ratio blows up when between == 0 for some question at a layer (at
    layer 0 two prompts with identical last tokens have identical embeddings), so we
    take mean(within) / mean(between) instead. Non-finite results become NaN."""
    def ratio(w, b):
        with np.errstate(divide="ignore", invalid="ignore"):
            r = w / b
        return np.where(np.isfinite(r), r, np.nan)

    mean = ratio(within.mean(0), between.mean(0))
    idx = rng.integers(0, len(within), (B, len(within)))
    br = ratio(within[idx].mean(1), between[idx].mean(1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanpercentile(br, [2.5, 97.5], axis=0)
    return mean, lo, hi


# ------------------------------------------------------------- within / between ratio
def between_distance(H, LAST, shift, same_last_only):
    """Same template, different question: ||h[q,t] - h[q+shift,t]|| averaged over templates.

    With same_last_only, a (q, t) is used only if both prompts end in the same token.
    Returns [Q,L1]; NaN for questions with no usable template."""
    Q, T, L1, _ = H.shape
    total = np.zeros((Q, L1))
    count = np.zeros((Q, 1))
    for t in range(T):
        dist = np.linalg.norm(H[:, t] - np.roll(H[:, t], shift, axis=0), axis=-1)
        if same_last_only:
            ok = LAST[:, t] == np.roll(LAST[:, t], shift)
        else:
            ok = np.ones(Q, dtype=bool)
        total += np.where(ok[:, None], dist, 0.0)
        count += ok[:, None]
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def within_between(H, LAST, raw, pair_mask, rng, n_shifts, same_last_only):
    """Per-question within [Q,L1] and between [Q,L1] distances, or None if Q < 2.

    within  = mean raw distance over the template pairs selected by pair_mask
    between = mean over `n_shifts` random question pairings of between_distance"""
    Q = len(H)
    if Q < 2:
        return None
    if n_shifts == 1:
        shifts = [int(rng.integers(1, Q))]
    else:
        shifts = rng.choice(np.arange(1, Q), size=min(n_shifts, Q - 1), replace=False)
    between = np.mean([between_distance(H, LAST, int(k), same_last_only) for k in shifts], axis=0)
    return per_question_mean(raw, pair_mask), between


def ratio_curve(within, between, B, rng):
    """(mean, lo, hi, n_questions_used) after dropping questions with undefined distances."""
    keep = np.isfinite(within).all(1) & np.isfinite(between).all(1)
    if keep.sum() < 2:
        nan = np.full(within.shape[1], np.nan)
        return nan, nan, nan, int(keep.sum())
    return (*boot_ratio(within[keep], between[keep], B, rng), int(keep.sum()))


# ------------------------------------------------------------------ check vs the paper
def check_against_paper(path, keys, qids, pairs, raw, G):
    """Compare our recomputed ||dh|| and grad norms to the paper's own output jsonl."""
    pidx = {pr: p for p, pr in enumerate(pairs)}
    kidx = {k: i for i, k in enumerate(keys)}
    qmap = {str(q): n for n, q in enumerate(qids)}
    rel_err_dz, rel_err_g = [], []
    for line in open(path):
        r = json.loads(line)
        q = qmap.get(str(r["question_id"]))
        if q is None or r["prompt_key0"] not in kidx or r["prompt_key1"] not in kidx:
            continue
        i, j = kidx[r["prompt_key0"]], kidx[r["prompt_key1"]]
        if (i, j) not in pidx:
            continue
        ref_dz = np.array(r["delta_z_norm_list"])
        ref_g = np.array(r["grads_norm_list"])
        rel_err_dz.append(np.max(np.abs(raw[q, pidx[(i, j)]] - ref_dz) / (np.abs(ref_dz) + 1e-8)))
        rel_err_g.append(np.max(np.abs(G[q, i] - ref_g) / (np.abs(ref_g) + 1e-8)))
    if not rel_err_dz:
        print("[check] no overlapping (question, pair) rows found in the paper results file")
        return
    print(f"[check] compared {len(rel_err_dz)} (question, pair) rows against the paper's output")
    print(f"[check] ||dh||   max rel err: {max(rel_err_dz):.2e}   (median over rows {np.median(rel_err_dz):.2e})")
    print(f"[check] ||grad|| max rel err: {max(rel_err_g):.2e}   (median over rows {np.median(rel_err_g):.2e})")
    ok = max(rel_err_dz) < 1e-2 and max(rel_err_g) < 1e-2
    print("[check] PASS" if ok else "[check] MISMATCH: investigate before trusting the new metrics")


# ------------------------------------------------------------------------------ main
def write_summary(curves, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "metric", "layer", "mean", "ci_lo", "ci_hi"])
        for (group, metric), (mean, lo, hi) in curves.items():
            for layer in range(len(mean)):
                w.writerow([group, metric, layer, mean[layer], lo[layer], hi[layer]])


def print_table(curves, n_entries):
    sel = sorted({0, 1, n_entries // 4, n_entries // 2, 3 * n_entries // 4, n_entries - 2, n_entries - 1})
    print("\nlayer entries shown:", sel, "(0 = embeddings, last = final block output)")
    rows = [("all", m) for m in ["raw", "hnorm", "rel0", "cos", RATIO]] + [("same_last_token", RATIO)]
    for group, metric in rows:
        if (group, metric) in curves:
            label = f"{metric}[{group}]" if metric == RATIO else metric
            print(f"{label:>40}: " + "  ".join(f"{curves[(group, metric)][0][l]:8.3f}" for l in sel))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump_dir", required=True)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--paper_results", default=None)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    dump_dir = os.path.abspath(args.dump_dir)
    out_dir = args.out_dir or os.path.join(os.path.dirname(dump_dir), "analysis")
    os.makedirs(out_dir, exist_ok=True)

    keys, qids, H, G, LAST = load_dumps(dump_dir)
    Q, T, L1, D = H.shape
    print(f"loaded {Q} questions x {T} templates x {L1} layer entries x dim {D}")
    pairs, norms, M, same_last = pair_metrics(H, G, LAST)
    masks = {"all": np.ones_like(same_last), "same_last_token": same_last, "diff_last_token": ~same_last}
    print({g: int(m.sum()) for g, m in masks.items()}, "pairs per group (summed over questions)")
    if args.paper_results:
        check_against_paper(args.paper_results, keys, qids, pairs, M["raw"], G)

    curves = {}  # (group, metric) -> (mean, lo, hi), each [L1]
    for group in PAIR_GROUPS:
        for metric in PAIR_METRICS:
            curves[(group, metric)] = boot_ci(per_question_mean(M[metric], masks[group]), args.bootstrap, rng)
    curves[("all", "hnorm")] = boot_ci(norms.mean(1), args.bootstrap, rng)
    curves[("all", "gradnorm")] = boot_ci(G.mean(1), args.bootstrap, rng)

    # "all": every template pair vs. one question pairing (as in the first version).
    # "same_last_token": matched, only same-last-token pairs on both sides, several pairings.
    ratio_setups = [("all", 1, False), ("same_last_token", MATCHED_SHIFTS, True)]
    for group, n_shifts, same_last_only in ratio_setups:
        pair = within_between(H, LAST, M["raw"], masks[group], rng, n_shifts, same_last_only)
        if pair is None:
            continue
        mean, lo, hi, n_used = ratio_curve(*pair, args.bootstrap, rng)
        curves[(group, RATIO)] = (mean, lo, hi)
        print(f"ratio[{group}]: {n_used}/{Q} questions usable")

    write_summary(curves, os.path.join(out_dir, "summary.csv"))
    print_table(curves, L1)

    model_name = os.path.basename(os.path.dirname(os.path.dirname(dump_dir)))
    fig_path = os.path.join(out_dir, "metrics.png")
    if plot_summary(curves, L1, f"{model_name} | {Q} questions", fig_path):
        print("\nwrote", fig_path)
    else:
        print("matplotlib not installed; skipped plot (summary.csv still written)")
    print("wrote", os.path.join(out_dir, "summary.csv"))


if __name__ == "__main__":
    main()
