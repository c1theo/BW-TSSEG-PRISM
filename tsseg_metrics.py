"""
Official TSSB Segmentation Evaluation Metrics (Ermshaus, Schafer & Leser, DAMI 2023;
van den Burg & Williams, 2020) + Strictly Leave-One-Dataset-Out Split-Conformal
Segment-Boundary Uncertainty Calibration + Paired Statistical Tests.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats


def _clean_cps(cps: Sequence[int], n: int) -> List[int]:
    return sorted({int(c) for c in cps if 0 < int(c) < n})


def _partition(cps: Sequence[int], n: int) -> List[Tuple[int, int]]:
    pts = [0] + _clean_cps(cps, n) + [n]
    return [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]


def covering_score(true_cps: Sequence[int], pred_cps: Sequence[int], n: int) -> float:
    """Official TSSB Covering metric in [0, 1] (van den Burg & Williams 2020; Ermshaus et al. 2023)."""
    if n <= 0:
        return 1.0
    g_segs = _partition(true_cps, n)
    p_segs = _partition(pred_cps, n)
    total = 0.0
    for a, b in g_segs:
        len_g = b - a
        best_j = 0.0
        for pa, pb in p_segs:
            inter = max(0, min(b, pb) - max(a, pa))
            if inter > 0:
                union = max(b, pb) - min(a, pa)
                j = float(inter) / float(union)
                if j > best_j:
                    best_j = j
        total += float(len_g) * best_j
    return float(total / float(n))


def f1_margin_score(
    true_cps: Sequence[int],
    pred_cps: Sequence[int],
    n: int,
    margin_frac: float = 0.01,
    include_zero: bool = True,
) -> float:
    """Official TSSB / TCPDBench F1 score with margin tolerance (default 1% of n, greedy 1-to-1 match)."""
    margin = max(1, int(round(margin_frac * float(n))))
    t_list = ([0] if include_zero else []) + _clean_cps(true_cps, n)
    p_list = ([0] if include_zero else []) + _clean_cps(pred_cps, n)

    if len(t_list) == 0 and len(p_list) == 0:
        return 1.0
    if len(t_list) == 0 or len(p_list) == 0:
        return 0.0

    used_p = set()
    tp = 0
    for t in t_list:
        best_j = -1
        best_d = margin + 1
        for j, p in enumerate(p_list):
            if j in used_p:
                continue
            d = abs(t - p)
            if d <= margin and d < best_d:
                best_d = d
                best_j = j
        if best_j >= 0:
            used_p.add(best_j)
            tp += 1

    prec = float(tp) / float(len(p_list))
    rec = float(tp) / float(len(t_list))
    if prec + rec <= 0.0:
        return 0.0
    return float(2.0 * prec * rec / (prec + rec))


def paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    """Two-sided paired Wilcoxon signed-rank test (a - b > 0 means a outperforms b)."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    wins = int(np.sum(diff > 1e-12))
    losses = int(np.sum(diff < -1e-12))
    ties = int(len(diff) - wins - losses)
    if wins + losses == 0:
        p = 1.0
    else:
        p = float(stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)
    return {
        "mean_diff": float(np.mean(diff)),
        "p_value": p,
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


def friedman_ranks(score_matrix: np.ndarray, higher_is_better: bool = True) -> Tuple[np.ndarray, float, float]:
    """Friedman chi2, p-value, and mean rank across N_ds x K_arms."""
    N, K = score_matrix.shape
    ranks = np.zeros((N, K), dtype=np.float64)
    for i in range(N):
        vals = -score_matrix[i] if higher_is_better else score_matrix[i]
        ranks[i] = stats.rankdata(vals, method="average")
    stat, pval = stats.friedmanchisquare(*[score_matrix[:, j] for j in range(K)])
    return np.mean(ranks, axis=0), float(stat), float(pval)


def loo_conformal_boundary_eval(
    dataset_records: List[Dict],
    alphas: Sequence[float] = (0.10, 0.05),
) -> Dict[str, Dict[str, float]]:
    """
    Strictly Leave-One-Dataset-Out (LOO) Split-Conformal Segment-Boundary Uncertainty
    Calibration across the 75-dataset corpus (ZERO target peeking on held-out series!).

    For every true change point t_true in a series with at least one detected change point,
    let tau_hat be the nearest detected change point and s(tau_hat) be its strictly
    unsupervised local profile half-prominence width (in samples).
    Nonconformity score: r = |t_true - tau_hat| / max(1.0, s(tau_hat)).
    For held-out dataset i, q_{1-alpha}^{(-i)} is the exact finite-sample quantile over
    ALL other 74 datasets j != i, yielding conformal boundary interval:
      [tau_hat - q_{1-alpha}^{(-i)} * s(tau_hat), tau_hat + q_{1-alpha}^{(-i)} * s(tau_hat)].
    """
    # Collect per-dataset (norm_err, scale, series_len) pairs for every true CP in datasets with >=1 pred CP
    per_ds_pairs: List[List[Tuple[float, float, int]]] = []
    for rec in dataset_records:
        pairs: List[Tuple[float, float, int]] = []
        true_cps = rec["true_cps"]
        pred_cps = rec["pred_cps"]
        pred_scales = rec["pred_scales"]
        n = int(rec["length"])
        if len(true_cps) > 0 and len(pred_cps) > 0:
            for t in true_cps:
                dists = [abs(int(t) - int(p)) for p in pred_cps]
                j = int(np.argmin(dists))
                sc = max(1.0, float(pred_scales[j]))
                pairs.append((float(dists[j]) / sc, sc, n))
        per_ds_pairs.append(pairs)

    out: Dict[str, Dict[str, float]] = {}
    for alpha in alphas:
        covered_flags: List[float] = []
        rel_halfwidths: List[float] = []
        abs_halfwidths: List[float] = []
        for i in range(len(per_ds_pairs)):
            if not per_ds_pairs[i]:
                continue
            cal_scores = [p[0] for j, plist in enumerate(per_ds_pairs) if j != i for p in plist]
            m = len(cal_scores)
            k = int(np.ceil((m + 1) * (1.0 - alpha)))
            q = float("inf") if k > m else float(np.partition(np.asarray(cal_scores), k - 1)[k - 1])
            for r_err, sc, n in per_ds_pairs[i]:
                covered_flags.append(1.0 if r_err <= q + 1e-12 else 0.0)
                hw = q * sc
                abs_halfwidths.append(hw)
                rel_halfwidths.append(min(1.0, hw / float(n)))

        key = f"alpha_{int(round(alpha * 100)):03d}"
        out[key] = {
            "target_coverage": float(1.0 - alpha),
            "n_evaluated_true_cps": int(len(covered_flags)),
            "empirical_coverage": float(np.mean(covered_flags)) if covered_flags else 0.0,
            "mean_halfwidth_pct_of_series": float(100.0 * np.mean(rel_halfwidths)) if rel_halfwidths else 0.0,
            "median_halfwidth_samples": float(np.median(abs_halfwidths)) if abs_halfwidths else 0.0,
        }
    return out
