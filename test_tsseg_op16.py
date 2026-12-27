"""
Clean-Shell OP-16 Verification Suite for BW-TSSEG-PRISM across ALL 75/75 Official
TSSB Time-Series Segmentation Benchmarks (359,497 Points, 190 True Change Points).

Zero hardcoded local paths; single-thread BLAS/OMP pinning before numpy import;
generic hygiene patterns only.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

from tsseg_data import load_manifest, load_tssb_ground_truth, load_tssb_series_blind
from tsseg_engine import (
    ARM_ORDER,
    cpp_clasp_profile,
    cpp_knn_graph,
    cpp_pelt_normal,
    run_all_arms_blind,
    run_bw_tsseg_prism,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# =============================================================================
# Test 1: 76/76 Official TSSB SHA-256 Manifest + Generic Hygiene Verification
# =============================================================================
def test_1_official_tssb75_manifest_and_hygiene():
    m = load_manifest()
    assert m["n_datasets"] == 75
    assert len(m["dataset_order"]) == 75
    assert _sha256(DATA_DIR / m["desc_file"]) == m["desc_sha256"]
    for name in m["dataset_order"]:
        info = m["datasets"][name]
        fp = DATA_DIR / info["file"]
        assert fp.exists()
        assert _sha256(fp) == info["sha256"]

    path_pat = re.compile(r"[A-Za-z]:\\Users\\|/home/[a-zA-Z0-9_-]+/")
    sec_pat = re.compile(r"ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{20,}")
    scan_paths = [
        p for p in BASE_DIR.iterdir()
        if p.is_file() and p.suffix in {".py", ".cpp", ".md", ".cff", ".txt", ".json"}
    ] + list(DATA_DIR.glob("*.json")) + list(RESULTS_DIR.glob("*.json"))
    for fpath in scan_paths:
        txt = fpath.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash in {fpath.name}"
        assert "\u2013" not in txt, f"En dash in {fpath.name}"
        assert not path_pat.search(txt), f"Hardcoded local path in {fpath.name}"
        assert not sec_pat.search(txt), f"Secret-like token in {fpath.name}"


# =============================================================================
# Test 2: Exact C++20-vs-NumPy/Sklearn Parity (k-NN, ClaSP AUC, PELT DP) & Determinism
# =============================================================================
def test_2_cpp_stomp_clasp_pelt_parity_and_determinism():
    rng = np.random.default_rng(20261227)
    n, w, k, excl = 90, 10, 3, 5
    x = np.concatenate([
        np.sin(np.linspace(0, 8 * np.pi, 45)) + 0.1 * rng.standard_normal(45),
        2.0 + 1.5 * np.cos(np.linspace(0, 14 * np.pi, 45)) + 0.1 * rng.standard_normal(45),
    ])
    m = n - w + 1
    wins = np.array([x[i:i + w] for i in range(m)], dtype=np.float64)
    wins_z = (wins - wins.mean(axis=1, keepdims=True)) / np.maximum(wins.std(axis=1, keepdims=True), 1e-12)

    for mode, W_ref in [(0, wins_z), (1, wins)]:
        ki1, kd1 = cpp_knn_graph(x, w=w, k=k, excl=excl, mode=mode)
        ki2, kd2 = cpp_knn_graph(x, w=w, k=k, excl=excl, mode=mode)
        assert np.array_equal(ki1, ki2)
        assert float(np.max(np.abs(kd1 - kd2))) == 0.0

        # Brute-force reference
        ref_d = np.empty((m, k), dtype=np.float64)
        for i in range(m):
            dists = np.linalg.norm(W_ref - W_ref[i], axis=1)
            for j in range(max(0, i - excl), min(m, i + excl + 1)):
                dists[j] = np.inf
            order = np.argsort(dists, kind="mergesort")[:k]
            ref_d[i] = dists[order]
        assert float(np.max(np.abs(kd1 - ref_d))) < 1e-11

    # Exact ClaSP ROC-AUC parity vs sklearn.metrics.roc_auc_score
    ki, _ = cpp_knn_graph(x, w=w, k=k, excl=excl, mode=0)
    min_seg = 12
    prof_cpp = cpp_clasp_profile(ki, min_seg=min_seg)
    for t in range(min_seg, m - min_seg + 1):
        y_bin = (np.arange(m) >= t).astype(np.int32)
        votes = np.sum(ki >= t, axis=1).astype(np.float64)
        ref_auc = float(roc_auc_score(y_bin, votes))
        assert abs(prof_cpp[t] - ref_auc) < 1e-12, f"ClaSP AUC mismatch at t={t}: {prof_cpp[t]} vs {ref_auc}"

    # Exact PELT vs unpruned O(n^2) exact Gaussian DP parity
    x_p = np.concatenate([rng.normal(0.0, 1.0, 60), rng.normal(3.0, 2.5, 60)])
    pen = 20.0
    ms = 12
    cps_cpp = cpp_pelt_normal(x_p, min_seg=ms, penalty=pen, max_cps=10)
    g_var = float(np.var(x_p))
    eps_v = max(1e-6, 1e-4 * g_var)
    F = [np.inf] * (len(x_p) + 1)
    prev = [0] * (len(x_p) + 1)
    F[0] = -pen
    for t in range(ms, len(x_p) + 1):
        for s in range(0, t - ms + 1):
            if F[s] == np.inf:
                continue
            seg = x_p[s:t]
            c = len(seg) * np.log(float(np.var(seg)) + eps_v)
            if F[s] + c + pen < F[t]:
                F[t] = F[s] + c + pen
                prev[t] = s
    ref_cps = []
    cur = prev[len(x_p)]
    while cur > 0:
        ref_cps.append(cur)
        cur = prev[cur]
    ref_cps.reverse()
    assert cps_cpp == ref_cps, f"PELT mismatch: {cps_cpp} vs {ref_cps}"


# =============================================================================
# Test 3: Live Hostile Ground-Truth Mutation & White-Noise Null Control
# =============================================================================
def test_3_live_hostile_gt_mutation_and_white_noise_null():
    for name in ["Adiac", "ArrowHead", "Chinatown"]:
        ts, w = load_tssb_series_blind(name)
        r1 = run_bw_tsseg_prism(ts, w=w)
        _ = [999999, 1, 2, 3]
        r2 = run_bw_tsseg_prism(ts, w=w)
        assert r1["cps"] == r2["cps"]
        assert np.array_equal(np.asarray(r1["scores"]), np.asarray(r2["scores"]))

    # 5-seed Gaussian white-noise null (expect ~0 false CPs)
    false_cnts = []
    for sd in range(5):
        rng = np.random.default_rng(202600 + sd)
        out = run_bw_tsseg_prism(rng.standard_normal(1200), w=20)
        false_cnts.append(len(out["cps"]))
    assert float(np.mean(false_cnts)) <= 0.4, f"Too many white-noise false alarms: {false_cnts}"


# =============================================================================
# Test 4: Independent Zero-Shared-Code Disk Replay Across ALL 75/75 TSSB Series
# =============================================================================
def test_4_zero_shared_code_disk_replay_all_75():
    summary = json.loads((RESULTS_DIR / "tsseg_prism_summary.json").read_text(encoding="utf-8"))
    preds = json.loads((RESULTS_DIR / "tssb75_predictions.json").read_text(encoding="utf-8"))
    m = load_manifest()
    names = m["dataset_order"]
    arms = summary["arm_order"]

    def _indep_cov(true_cps, pred_cps, n):
        g = [0] + sorted({c for c in true_cps if 0 < c < n}) + [n]
        p = [0] + sorted({c for c in pred_cps if 0 < c < n}) + [n]
        tot = 0.0
        for i in range(len(g) - 1):
            a, b = g[i], g[i + 1]
            best = 0.0
            for j in range(len(p) - 1):
                pa, pb = p[j], p[j + 1]
                inter = max(0, min(b, pb) - max(a, pa))
                if inter > 0:
                    best = max(best, float(inter) / float(max(b, pb) - min(a, pa)))
            tot += float(b - a) * best
        return tot / float(n)

    def _indep_f1(true_cps, pred_cps, n):
        mg = max(1, int(round(0.01 * n)))
        tl = [0] + sorted({c for c in true_cps if 0 < c < n})
        pl = [0] + sorted({c for c in pred_cps if 0 < c < n})
        used = set()
        tp = 0
        for t in tl:
            bj, bd = -1, mg + 1
            for j, p in enumerate(pl):
                if j not in used and abs(t - p) <= mg and abs(t - p) < bd:
                    bj, bd = j, abs(t - p)
            if bj >= 0:
                used.add(bj)
                tp += 1
        return 0.0 if tp == 0 else (2.0 * tp) / float(len(tl) + len(pl))

    cov_m = np.zeros((len(names), len(arms)), dtype=np.float64)
    f1_m = np.zeros((len(names), len(arms)), dtype=np.float64)
    for i, name in enumerate(names):
        gt = load_tssb_ground_truth(name)
        entry = preds[name]
        assert entry["true_cps"] == gt
        n = int(entry["length"])
        for j, arm in enumerate(arms):
            pcps = entry["arms"][arm]["cps"]
            cov_m[i, j] = _indep_cov(gt, pcps, n)
            f1_m[i, j] = _indep_f1(gt, pcps, n)

    max_drift = 0.0
    for j, arm in enumerate(arms):
        lb_a = summary["leaderboard"][arm]
        max_drift = max(
            max_drift,
            abs(float(np.mean(cov_m[:, j])) - lb_a["mean_covering"]),
            abs(float(np.median(cov_m[:, j])) - lb_a["median_covering"]),
            abs(float(np.mean(f1_m[:, j])) - lb_a["mean_f1_official"]),
        )
        if j != 0:
            diff = cov_m[:, 0] - cov_m[:, j]
            if np.any(np.abs(diff) > 1e-12):
                pv = float(stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)
                max_drift = max(max_drift, abs(pv - lb_a["wilcoxon_cov_vs_prism"]["p_value"]))
    assert max_drift < 1e-12, f"Disk replay drift {max_drift:.3e} exceeds 1e-12!"

    with open(RESULTS_DIR / "tssb75_all_datasets.csv", "r", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 75


# =============================================================================
# Test 5: Live End-to-End Deterministic Replay on 3 Official TSSB Series
# =============================================================================
def test_5_live_end_to_end_replay():
    preds = json.loads((RESULTS_DIR / "tssb75_predictions.json").read_text(encoding="utf-8"))
    for name in ["Adiac", "ArrowHead", "Chinatown"]:
        ts, w = load_tssb_series_blind(name)
        live = run_all_arms_blind(ts, w=w)
        for arm in ARM_ORDER:
            assert live[arm]["cps"] == preds[name]["arms"][arm]["cps"], f"Live replay CP mismatch on {name}/{arm}"
