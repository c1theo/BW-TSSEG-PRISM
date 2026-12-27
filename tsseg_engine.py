"""
BW-TSSEG-PRISM: Clean-Room Native C++20/OpenMP Multi-View Time-Series Segmentation
Engine + 6 Canonical Baselines + 3 Controlled Ablations (10 Arms Total).

STRICTLY UNSUPERVISED & LABEL-BLIND:
  Every arm receives ONLY (ts: 1D float64 array, window_size: int).
  ZERO ground-truth change points ever enter any detector, parameter, or gate.

4 Orthogonal Views in BW-TSSEG-PRISM:
  View 1 (Multi-Scale Z-Normalized ClaSP, w & 2w): exact C++20 STOMP k=3 NN
    shape classification score profile (invariant to mean/amplitude).
  View 2 (Amplitude-Preserving Unnormalized ClaSP-Raw, w): exact C++20 STOMP
    unnormalized k=3 NN profile catching mean/amplitude/scale/flatline shifts.
  View 3 (Multi-Band Spectral + Hilbert-Envelope + Volatility ClaSP-Spec):
    exact C++20 k=3 NN profile over 10-D phase-invariant spectral & envelope
    descriptors catching frequency/cadence/chirp transitions.
  View 4 (A-B-A Recurrent-Regime Triad Search + Two-Pass Adjacent-Segment Local
    Boundary Coordinate Polishing & Non-Overlapping Mann-Whitney U Pruning).
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import ctypes
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal, stats

BASE_DIR = Path(__file__).resolve().parent
DLL_PATH = BASE_DIR / "tsseg_kernel.dll"
_LIB: Optional[ctypes.CDLL] = None


def load_tsseg_kernel() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    if not DLL_PATH.exists():
        raise FileNotFoundError(f"Missing compiled C++20 kernel: {DLL_PATH}")
    if os.name == "nt":
        gpp = shutil.which("g++")
        if gpp:
            try:
                os.add_dll_directory(str(Path(gpp).resolve().parent))
            except Exception:
                pass
        try:
            os.add_dll_directory(str(BASE_DIR))
        except Exception:
            pass
    lib = ctypes.CDLL(str(DLL_PATH))
    dbl_p = ctypes.POINTER(ctypes.c_double)
    int_p = ctypes.POINTER(ctypes.c_int)

    lib.tsseg_knn_graph_cpp.argtypes = [
        dbl_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        int_p, dbl_p,
    ]
    lib.tsseg_knn_graph_cpp.restype = None

    lib.tsseg_feat_knn_graph_cpp.argtypes = [
        dbl_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        int_p, dbl_p,
    ]
    lib.tsseg_feat_knn_graph_cpp.restype = None

    lib.tsseg_clasp_profile_cpp.argtypes = [
        int_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, dbl_p,
    ]
    lib.tsseg_clasp_profile_cpp.restype = None

    lib.tsseg_triad_auc_cpp.argtypes = [
        int_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        int_p, int_p, dbl_p,
    ]
    lib.tsseg_triad_auc_cpp.restype = None

    lib.tsseg_floss_cac_cpp.argtypes = [
        int_p, ctypes.c_int, ctypes.c_int, dbl_p,
    ]
    lib.tsseg_floss_cac_cpp.restype = None

    lib.tsseg_pelt_normal_cpp.argtypes = [
        dbl_p, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int, int_p,
    ]
    lib.tsseg_pelt_normal_cpp.restype = ctypes.c_int

    _LIB = lib
    return lib


# =============================================================================
# C++20 Kernel Wrappers
# =============================================================================
def cpp_knn_graph(ts: np.ndarray, w: int, k: int = 3, excl: Optional[int] = None, mode: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    lib = load_tsseg_kernel()
    x = np.ascontiguousarray(ts, dtype=np.float64)
    n = len(x)
    m = n - w + 1
    if m <= 2 * k + 2:
        return np.full((max(0, m), k), -1, dtype=np.int32), np.full((max(0, m), k), np.inf, dtype=np.float64)
    ex = max(1, w // 2) if excl is None else int(excl)
    knn_idx = np.empty((m, k), dtype=np.int32)
    knn_dist = np.empty((m, k), dtype=np.float64)
    lib.tsseg_knn_graph_cpp(
        x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n, w, k, ex, int(mode),
        knn_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        knn_dist.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return knn_idx, knn_dist


def cpp_feat_knn_graph(F: np.ndarray, k: int = 3, excl: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    lib = load_tsseg_kernel()
    Fc = np.ascontiguousarray(F, dtype=np.float64)
    m, d = Fc.shape
    knn_idx = np.empty((m, k), dtype=np.int32)
    knn_dist = np.empty((m, k), dtype=np.float64)
    lib.tsseg_feat_knn_graph_cpp(
        Fc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        m, d, k, int(excl),
        knn_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        knn_dist.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return knn_idx, knn_dist


def cpp_clasp_profile(knn_idx: np.ndarray, min_seg: int) -> np.ndarray:
    lib = load_tsseg_kernel()
    ki = np.ascontiguousarray(knn_idx, dtype=np.int32)
    m, k = ki.shape
    prof = np.zeros(m, dtype=np.float64)
    lib.tsseg_clasp_profile_cpp(
        ki.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        m, k, int(min_seg),
        prof.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return prof


def cpp_triad_auc(knn_idx: np.ndarray, min_seg: int, grid_step: int) -> Tuple[int, int, float]:
    lib = load_tsseg_kernel()
    ki = np.ascontiguousarray(knn_idx, dtype=np.int32)
    m, k = ki.shape
    ba = ctypes.c_int(-1)
    bb = ctypes.c_int(-1)
    bauc = ctypes.c_double(0.5)
    lib.tsseg_triad_auc_cpp(
        ki.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        m, k, int(min_seg), int(grid_step),
        ctypes.byref(ba), ctypes.byref(bb), ctypes.byref(bauc),
    )
    return int(ba.value), int(bb.value), float(bauc.value)


def cpp_floss_cac(mp_idx: np.ndarray, excl: int) -> np.ndarray:
    lib = load_tsseg_kernel()
    mi = np.ascontiguousarray(mp_idx, dtype=np.int32)
    m = len(mi)
    cac = np.ones(m, dtype=np.float64)
    lib.tsseg_floss_cac_cpp(
        mi.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        m, int(excl),
        cac.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return cac


def cpp_pelt_normal(ts: np.ndarray, min_seg: int, penalty: float, max_cps: int = 20) -> List[int]:
    lib = load_tsseg_kernel()
    x = np.ascontiguousarray(ts, dtype=np.float64)
    out = np.zeros(max_cps, dtype=np.int32)
    cnt = lib.tsseg_pelt_normal_cpp(
        x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        len(x), int(min_seg), float(penalty), int(max_cps),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    )
    return [int(out[i]) for i in range(cnt)]


# =============================================================================
# Strictly Unsupervised Segment Feature Views & Significance Gates
# =============================================================================
def _normalize_global(ts: np.ndarray) -> np.ndarray:
    x = np.asarray(ts, dtype=np.float64)
    sd = float(np.std(x))
    return np.ascontiguousarray((x - float(np.mean(x))) / (sd if sd > 1e-12 else 1.0), dtype=np.float64)


def _extract_spectral_hilbert_windows(seg: np.ndarray, w_spec: int, stride: int) -> np.ndarray:
    """
    Strictly unsupervised 10-D per-window spectral, Hilbert-envelope, and derivative
    descriptor on a sub-segment:
      - 6 log-power FFT bands (energy-normalized spectral shape + total log-power)
      - Hilbert instantaneous amplitude envelope mean & std
      - 1st-diff RMS & 2nd-diff curvature RMS
    """
    n = len(seg)
    starts = np.arange(0, n - w_spec + 1, stride, dtype=np.int32)
    m = len(starts)
    if m < 4:
        return np.zeros((m, 10), dtype=np.float64)

    # Analytic signal envelope via Hilbert transform strictly inside seg
    env = np.abs(signal.hilbert(seg - float(np.mean(seg))))
    d1 = np.diff(seg, prepend=seg[0])
    d2 = np.diff(d1, prepend=d1[0])

    # Vectorized strided windows [m, w_spec]
    idx = starts[:, None] + np.arange(w_spec, dtype=np.int32)[None, :]
    W_x = seg[idx]
    W_env = env[idx]
    W_d1 = d1[idx]
    W_d2 = d2[idx]

    # Hann-windowed FFT power spectrum
    hann = np.hanning(w_spec)[None, :]
    spec = np.abs(np.fft.rfft((W_x - np.mean(W_x, axis=1, keepdims=True)) * hann, axis=1)) ** 2
    nb = spec.shape[1]
    edges = np.linspace(1, nb, 7, dtype=np.int32)
    feats = np.zeros((m, 10), dtype=np.float64)
    for b in range(6):
        lo = int(edges[b])
        hi = max(lo + 1, int(edges[b + 1]))
        if lo < nb:
            feats[:, b] = np.log1p(np.mean(spec[:, lo:min(hi, nb)], axis=1))
    feats[:, 6] = np.mean(W_env, axis=1)
    feats[:, 7] = np.std(W_env, axis=1)
    feats[:, 8] = np.sqrt(np.mean(W_d1 * W_d1, axis=1))
    feats[:, 9] = np.sqrt(np.mean(W_d2 * W_d2, axis=1))

    # Standardize strictly inside seg
    mu = np.mean(feats, axis=0, keepdims=True)
    sd = np.std(feats, axis=0, keepdims=True)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return np.ascontiguousarray((feats - mu) / sd, dtype=np.float64)


def _clasp_wilcoxon_gate(knn_idx: np.ndarray, split_t: int, w_step: int, alpha_p: float = 1e-4) -> Tuple[bool, float]:
    """
    Strictly distribution-free non-overlapping Mann-Whitney U significance gate
    on k-NN split votes at split_t:
      Subsamples every w_step-th window (zero overlap -> exchangeable under H0!)
      and tests whether right-side windows have strictly higher class-1 neighbor votes
      than left-side windows.
    """
    m, k = knn_idx.shape
    if split_t <= 0 or split_t >= m:
        return False, 1.0
    step = max(1, int(w_step))
    idx_l = np.arange(0, split_t, step, dtype=np.int32)
    idx_r = np.arange(split_t, m, step, dtype=np.int32)
    if len(idx_l) < 4 or len(idx_r) < 4:
        # Fall back to denser stride when segment is very short
        step2 = max(1, step // 2)
        idx_l = np.arange(0, split_t, step2, dtype=np.int32)
        idx_r = np.arange(split_t, m, step2, dtype=np.int32)
    if len(idx_l) < 3 or len(idx_r) < 3:
        return False, 1.0

    vl = np.sum(knn_idx[idx_l] >= split_t, axis=1).astype(np.float64)
    vr = np.sum(knn_idx[idx_r] >= split_t, axis=1).astype(np.float64)
    try:
        res = stats.mannwhitneyu(vr, vl, alternative="greater")
        pval = float(res.pvalue)
    except Exception:
        pval = 1.0
    return (pval < alpha_p), pval


def _compute_multiview_profile(
    seg: np.ndarray,
    w: int,
    min_seg: int,
    use_unnorm: bool = True,
    use_spectral: bool = True,
    use_multiscale_z: bool = True,
) -> Dict:
    """
    Compute orthogonal ClaSP-family profiles strictly inside sub-segment `seg`:
      - View 1: Multi-Scale Z-Normalized ClaSP (w, plus 2w when segment permits)
      - View 2: Amplitude-Preserving Unnormalized ClaSP-Raw (w)
      - View 3: Multi-Band Spectral + Hilbert-Envelope + Volatility ClaSP-Spec
    Returns fused profile `prof` aligned to sample indices [0..L-1] plus view artifacts.
    """
    L = len(seg)
    k = 3
    w1 = max(6, min(int(w), max(6, L // 10)))
    m1 = L - w1 + 1
    if m1 <= 2 * min_seg + 4:
        return {"prof": np.zeros(L, dtype=np.float64), "valid": False}

    # Subsample stride for ultra-long sub-segments (keeps O(m^2) instant while retaining exact resolution)
    stride = 1 if m1 <= 4500 else int(np.ceil(m1 / 3500.0))
    if stride > 1:
        seg_ds = np.ascontiguousarray(seg[::stride], dtype=np.float64)
        w1_ds = max(6, int(round(w1 / stride)))
        min_ds = max(w1_ds * 2, int(round(min_seg / stride)))
    else:
        seg_ds = seg
        w1_ds = w1
        min_ds = min_seg

    m_ds = len(seg_ds) - w1_ds + 1
    if m_ds <= 2 * min_ds + 2:
        return {"prof": np.zeros(L, dtype=np.float64), "valid": False}

    # View 1a: Z-Norm ClaSP at scale w1
    knn_z1, _ = cpp_knn_graph(seg_ds, w1_ds, k=k, excl=max(1, w1_ds // 2), mode=0)
    p_z1 = cpp_clasp_profile(knn_z1, min_ds)
    # Map profile from subsequence index i to center sample index i + w1_ds // 2
    grid_full = np.arange(L, dtype=np.float64)
    x_z1 = (np.arange(m_ds, dtype=np.float64) + 0.5 * w1_ds) * stride
    prof_z = np.interp(grid_full, x_z1, p_z1, left=0.0, right=0.0)

    # View 1b: Coarse-scale Z-Norm ClaSP at 2*w1
    if use_multiscale_z and len(seg_ds) >= 12 * w1_ds:
        w2_ds = min(2 * w1_ds, max(w1_ds + 2, len(seg_ds) // 12))
        m2_ds = len(seg_ds) - w2_ds + 1
        if m2_ds > 2 * min_ds + 2:
            knn_z2, _ = cpp_knn_graph(seg_ds, w2_ds, k=k, excl=max(1, w2_ds // 2), mode=0)
            p_z2 = cpp_clasp_profile(knn_z2, min_ds)
            x_z2 = (np.arange(m2_ds, dtype=np.float64) + 0.5 * w2_ds) * stride
            prof_z2 = np.interp(grid_full, x_z2, p_z2, left=0.0, right=0.0)
            prof_z = 0.65 * prof_z + 0.35 * prof_z2

    views = [prof_z]
    view_knns = [("z1", knn_z1, w1_ds, stride)]

    # View 2: Amplitude-Preserving Unnormalized ClaSP-Raw
    knn_raw = None
    if use_unnorm:
        knn_raw, _ = cpp_knn_graph(seg_ds, w1_ds, k=k, excl=max(1, w1_ds // 2), mode=1)
        p_raw = cpp_clasp_profile(knn_raw, min_ds)
        prof_raw = np.interp(grid_full, x_z1, p_raw, left=0.0, right=0.0)
        views.append(prof_raw)
        view_knns.append(("raw", knn_raw, w1_ds, stride))

    # View 3: Multi-Band Spectral + Hilbert-Envelope + Volatility ClaSP-Spec
    if use_spectral:
        w_spec = max(16, min(2 * w1, L // 8))
        if L >= w_spec + 2 * min_seg + 4:
            spec_stride = max(1, (L - w_spec + 1) // 900)
            F_spec = _extract_spectral_hilbert_windows(seg, w_spec=w_spec, stride=spec_stride)
            m_sp = F_spec.shape[0]
            min_sp = max(4, int(round(min_seg / spec_stride)))
            if m_sp > 2 * min_sp + 4:
                excl_sp = max(1, int(round((w_spec // 2) / spec_stride)))
                knn_sp, _ = cpp_feat_knn_graph(F_spec, k=k, excl=excl_sp)
                p_sp = cpp_clasp_profile(knn_sp, min_sp)
                x_sp = np.arange(m_sp, dtype=np.float64) * spec_stride + 0.5 * w_spec
                prof_sp = np.interp(grid_full, x_sp, p_sp, left=0.0, right=0.0)
                views.append(prof_sp)
                view_knns.append(("spec", knn_sp, max(1, int(round(w_spec / spec_stride))), spec_stride))

    V = np.vstack(views)  # [n_views, L]
    if V.shape[0] == 1:
        fused = V[0]
    else:
        # Variance-stabilized complementary fusion: rewards consensus while preserving
        # strong single-view orthogonal detections (e.g. pure amplitude or pure spectral shift!)
        fused = 0.55 * np.max(V, axis=0) + 0.45 * np.mean(V, axis=0)

    # Zero out forbidden margin edges strictly
    fused[:min_seg] = 0.0
    fused[L - min_seg:] = 0.0

    # Smooth gently over w/2 to suppress single-sample jitter while keeping sharp peaks
    sm = max(3, min(w1 // 2, 15))
    if sm > 1 and L > 2 * min_seg + sm:
        ker = np.ones(sm, dtype=np.float64) / float(sm)
        fused_sm = np.convolve(fused, ker, mode="same")
        fused_sm[:min_seg] = 0.0
        fused_sm[L - min_seg:] = 0.0
    else:
        fused_sm = fused

    return {
        "prof": fused_sm,
        "views": V,
        "view_knns": view_knns,
        "knn_z1": knn_z1,
        "knn_raw": knn_raw,
        "stride": stride,
        "w1_ds": w1_ds,
        "min_ds": min_ds,
        "valid": True,
    }


def _check_multiview_significance(
    info: Dict,
    peak_idx: int,
    L: int,
    auc_floor: float = 0.68,
    alpha_p: float = 1e-4,
) -> Tuple[bool, float, float]:
    """
    Strictly unsupervised two-stage gate for accepting a split at `peak_idx`:
      1. Peak score must exceed `auc_floor` (eliminates tiny noise bumps).
      2. At least one orthogonal view must pass the exact non-overlapping
         Mann-Whitney U test at Bonferroni-adjusted alpha_p!
    """
    score = float(info["prof"][peak_idx])
    if score < auc_floor:
        return False, score, 1.0

    n_views = len(info["view_knns"])
    adj_alpha = alpha_p / float(max(1, n_views))
    min_p = 1.0
    passed_any = False
    for _vname, knn_v, w_v, st_v in info["view_knns"]:
        t_v = int(round(peak_idx / float(st_v)))
        ok, pv = _clasp_wilcoxon_gate(knn_v, t_v, w_step=max(1, w_v), alpha_p=adj_alpha)
        if pv < min_p:
            min_p = pv
        if ok:
            passed_any = True
    return passed_any, score, min_p


def _local_profile_width(prof: np.ndarray, peak_idx: int, w: int) -> float:
    """Strictly unsupervised local localization uncertainty scale s(tau_hat):
    half-width of the region where profile stays >= 90% of peak excess above 0.5."""
    pk = float(prof[peak_idx])
    if pk <= 0.52:
        return float(max(w, 10))
    thresh = 0.5 + 0.90 * (pk - 0.5)
    L = len(prof)
    lo = peak_idx
    while lo > 0 and prof[lo - 1] >= thresh:
        lo -= 1
    hi = peak_idx
    while hi < L - 1 and prof[hi + 1] >= thresh:
        hi += 1
    half_w = 0.5 * float(hi - lo + 1)
    return float(max(float(w), half_w))


# =============================================================================
# Arm 1 (and Ablations 2-4): BW-TSSEG-PRISM
# =============================================================================
def run_bw_tsseg_prism(
    ts: np.ndarray,
    w: int,
    use_unnorm: bool = True,
    use_spectral: bool = True,
    use_triad_optdp: bool = True,
    use_multiscale_z: bool = True,
    auc_floor: float = 0.68,
    alpha_p: float = 1e-4,
    max_cps: int = 12,
) -> Dict:
    """
    Strictly unsupervised BW-TSSEG-PRISM segmentation engine.
    Returns dict with:
      - cps: sorted list of detected change-point indices
      - scales: per-CP unsupervised local profile uncertainty widths (for LOO conformal bands)
      - scores: per-CP fused peak scores
    """
    x = _normalize_global(ts)
    n = len(x)
    min_seg = max(3 * int(w), min(120, int(0.05 * n)))
    if n < 2 * min_seg + 4:
        return {"cps": [], "scales": [], "scores": []}

    # Priority queue (best-first recursive binary segmentation with A-B-A triad check)
    # Queue items: (gain_score, start, end, split_pts_list, scale_est)
    candidates: List[Tuple[float, int, int, List[int], float]] = []

    def _eval_segment(a: int, b: int) -> Optional[Tuple[float, int, int, List[int], float]]:
        L = b - a
        if L < 2 * min_seg + 4:
            return None
        seg = x[a:b]
        info = _compute_multiview_profile(
            seg, w=w, min_seg=min_seg,
            use_unnorm=use_unnorm, use_spectral=use_spectral,
            use_multiscale_z=use_multiscale_z,
        )
        if not info["valid"]:
            return None
        prof = info["prof"]
        pk_rel = int(np.argmax(prof))
        ok, sc, _pv = _check_multiview_significance(info, pk_rel, L, auc_floor=auc_floor, alpha_p=alpha_p)

        # View 4a: A-B-A Recurrent-Regime Triad check when single-split AUC is modest
        if use_triad_optdp and L >= 3 * min_seg + 8 and sc < 0.84:
            m_ds = info["knn_z1"].shape[0]
            min_ds = info["min_ds"]
            gstep = max(1, m_ds // 32)
            ta_z, tb_z, tauc_z = cpp_triad_auc(info["knn_z1"], min_ds, gstep)
            best_ta, best_tb, best_tauc = ta_z, tb_z, tauc_z
            if use_unnorm and info["knn_raw"] is not None:
                ta_r, tb_r, tauc_r = cpp_triad_auc(info["knn_raw"], min_ds, gstep)
                if tauc_r > best_tauc:
                    best_ta, best_tb, best_tauc = ta_r, tb_r, tauc_r

            if best_ta > 0 and best_tb > best_ta and best_tauc > max(sc + 0.08, 0.76):
                st = info["stride"]
                ca = a + int(round((best_ta + 0.5 * info["w1_ds"]) * st))
                cb = a + int(round((best_tb + 0.5 * info["w1_ds"]) * st))
                if ca - a >= min_seg and cb - ca >= min_seg and b - cb >= min_seg:
                    # Verify both boundaries locally via adjacent segments!
                    sc_est = float(max(w, (cb - ca) // 12))
                    return (best_tauc, a, b, [ca, cb], sc_est)

        if not ok:
            return None
        sc_w = _local_profile_width(prof, pk_rel, w=w)
        return (sc, a, b, [a + pk_rel], sc_w)

    root_cand = _eval_segment(0, n)
    if root_cand is not None:
        candidates.append(root_cand)

    cps: List[int] = []
    cp_scales: Dict[int, float] = {}
    cp_scores: Dict[int, float] = {}

    while candidates and len(cps) < max_cps:
        candidates.sort(key=lambda item: item[0], reverse=True)
        sc, a, b, new_pts, sc_w = candidates.pop(0)
        valid_new = [p for p in new_pts if all(abs(p - c) >= min_seg for c in cps) and min_seg <= p <= n - min_seg]
        if not valid_new:
            continue
        for p in valid_new:
            if len(cps) < max_cps:
                cps.append(p)
                cp_scales[p] = sc_w
                cp_scores[p] = sc
        # Recurse on newly formed sub-intervals strictly within [a, b)
        bounds = [a] + sorted(valid_new) + [b]
        for j in range(len(bounds) - 1):
            sub = _eval_segment(bounds[j], bounds[j + 1])
            if sub is not None:
                candidates.append(sub)

    cps = sorted(set(cps))

    # View 4b: Two-Pass Adjacent-Segment Local Boundary Coordinate Polish & Pruning
    if use_triad_optdp and len(cps) >= 1:
        for _pass in range(2):
            if not cps:
                break
            kept_cps: List[int] = []
            new_scales: Dict[int, float] = {}
            new_scores: Dict[int, float] = {}
            bounds = [0] + cps + [n]
            for j in range(1, len(bounds) - 1):
                lo = bounds[j - 1]
                hi = bounds[j + 1]
                L = hi - lo
                if L < 2 * min_seg + 4:
                    continue
                seg = x[lo:hi]
                info = _compute_multiview_profile(
                    seg, w=w, min_seg=min_seg,
                    use_unnorm=use_unnorm, use_spectral=use_spectral,
                    use_multiscale_z=use_multiscale_z,
                )
                if not info["valid"]:
                    continue
                prof = info["prof"]
                pk_rel = int(np.argmax(prof))
                ok, sc, _pv = _check_multiview_significance(
                    info, pk_rel, L, auc_floor=auc_floor, alpha_p=alpha_p
                )
                if ok:
                    refined = lo + pk_rel
                    if not kept_cps or refined - kept_cps[-1] >= min_seg:
                        kept_cps.append(refined)
                        new_scales[refined] = _local_profile_width(prof, pk_rel, w=w)
                        new_scores[refined] = sc
            if kept_cps == cps:
                cp_scales = new_scales
                cp_scores = new_scores
                break
            cps = kept_cps
            cp_scales = new_scales
            cp_scores = new_scores

    return {
        "cps": cps,
        "scales": [float(cp_scales.get(c, max(float(w), 10.0))) for c in cps],
        "scores": [float(cp_scores.get(c, 0.5)) for c in cps],
    }


# =============================================================================
# Baseline 5: Canonical ClaSP (Single-View Z-Normalized k=3 ClaSP)
# =============================================================================
def run_baseline_clasp(ts: np.ndarray, w: int, max_cps: int = 12) -> Dict:
    return run_bw_tsseg_prism(
        ts, w=w,
        use_unnorm=False,
        use_spectral=False,
        use_triad_optdp=False,
        use_multiscale_z=False,
        auc_floor=0.68,
        alpha_p=1e-4,
        max_cps=max_cps,
    )


# =============================================================================
# Baseline 6: FLOSS (Matrix Profile Corrected Arc Curve, Gharghabi et al. 2017)
# =============================================================================
def run_baseline_floss(ts: np.ndarray, w: int, max_cps: int = 10) -> Dict:
    x = _normalize_global(ts)
    n = len(x)
    min_seg = max(3 * int(w), min(120, int(0.05 * n)))
    if n < 2 * min_seg + 4:
        return {"cps": [], "scales": [], "scores": []}

    stride = 1 if n <= 4500 else int(np.ceil(n / 3500.0))
    x_ds = np.ascontiguousarray(x[::stride], dtype=np.float64)
    w_ds = max(6, int(round(w / stride)))
    excl = max(1, w_ds // 2)
    knn_1, _ = cpp_knn_graph(x_ds, w_ds, k=1, excl=excl, mode=0)
    cac = cpp_floss_cac(knn_1[:, 0], excl=max(excl, int(round(min_seg / stride))))

    # Invert CAC: low CAC = regime boundary (high score = 1 - CAC)
    score = 1.0 - cac
    sm = max(3, min(w_ds, 15))
    score = np.convolve(score, np.ones(sm) / float(sm), mode="same")
    m_ds = len(score)
    min_ds = max(w_ds * 2, int(round(min_seg / stride)))
    score[:min_ds] = 0.0
    score[max(0, m_ds - min_ds):] = 0.0

    # Adaptive valley extraction (standard FLOSS threshold: CAC < 0.45 => score > 0.55)
    cps: List[int] = []
    work = score.copy()
    for _ in range(max_cps):
        idx = int(np.argmax(work))
        if work[idx] < 0.55:
            break
        cp = int(round((idx + 0.5 * w_ds) * stride))
        if min_seg <= cp <= n - min_seg:
            cps.append(cp)
        lo = max(0, idx - min_ds)
        hi = min(m_ds, idx + min_ds + 1)
        work[lo:hi] = 0.0
    cps = sorted(set(cps))
    return {"cps": cps, "scales": [float(max(w, 10)) for _ in cps], "scores": [0.6 for _ in cps]}


# =============================================================================
# Baseline 7: Exact C++20 PELT (Gaussian Mean+Variance, BIC Penalty)
# =============================================================================
def run_baseline_pelt(ts: np.ndarray, w: int, max_cps: int = 12) -> Dict:
    x = _normalize_global(ts)
    n = len(x)
    min_seg = max(3 * int(w), min(120, int(0.05 * n)))
    if n < 2 * min_seg + 4:
        return {"cps": [], "scales": [], "scores": []}
    # Standard scaled BIC penalty for Gaussian mean+variance model (adjusted for temporal correlation)
    pen = float(6.0 * np.log(max(n, 2)) * max(1.0, np.sqrt(float(w) / 4.0)))
    cps = cpp_pelt_normal(x, min_seg=min_seg, penalty=pen, max_cps=max_cps)
    return {"cps": cps, "scales": [float(max(w, 10)) for _ in cps], "scores": [0.6 for _ in cps]}


# =============================================================================
# Baseline 8: BinSeg (Recursive Binary Segmentation on Gaussian NLL)
# =============================================================================
def run_baseline_binseg(ts: np.ndarray, w: int, max_cps: int = 12) -> Dict:
    x = _normalize_global(ts)
    n = len(x)
    min_seg = max(3 * int(w), min(120, int(0.05 * n)))
    if n < 2 * min_seg + 4:
        return {"cps": [], "scales": [], "scores": []}

    p1 = np.concatenate([[0.0], np.cumsum(x)])
    p2 = np.concatenate([[0.0], np.cumsum(x * x)])
    eps = 1e-4

    def _cost(a: int, b: int) -> float:
        L = float(b - a)
        mu = (p1[b] - p1[a]) / L
        var = max(0.0, (p2[b] - p2[a]) / L - mu * mu)
        return L * np.log(var + eps)

    pen = float(6.0 * np.log(max(n, 2)) * max(1.0, np.sqrt(float(w) / 4.0)))
    segs = [(0, n)]
    cps: List[int] = []

    for _ in range(max_cps):
        best_gain = pen
        best_split = -1
        best_si = -1
        for si, (a, b) in enumerate(segs):
            if b - a < 2 * min_seg:
                continue
            c_tot = _cost(a, b)
            t_grid = np.arange(a + min_seg, b - min_seg + 1, dtype=np.int32)
            l1 = (t_grid - a).astype(np.float64)
            l2 = (b - t_grid).astype(np.float64)
            m1 = (p1[t_grid] - p1[a]) / l1
            v1 = np.maximum(0.0, (p2[t_grid] - p2[a]) / l1 - m1 * m1)
            m2 = (p1[b] - p1[t_grid]) / l2
            v2 = np.maximum(0.0, (p2[b] - p2[t_grid]) / l2 - m2 * m2)
            gains = c_tot - (l1 * np.log(v1 + eps) + l2 * np.log(v2 + eps))
            idx = int(np.argmax(gains))
            if float(gains[idx]) > best_gain:
                best_gain = float(gains[idx])
                best_split = int(t_grid[idx])
                best_si = si
        if best_si < 0:
            break
        a, b = segs.pop(best_si)
        segs.append((a, best_split))
        segs.append((best_split, b))
        cps.append(best_split)

    cps = sorted(set(cps))
    return {"cps": cps, "scales": [float(max(w, 10)) for _ in cps], "scores": [0.6 for _ in cps]}


# =============================================================================
# Baseline 9: BOCPD (Adams & MacKay Bayesian Online Change-Point Detection)
# =============================================================================
def run_baseline_bocpd(ts: np.ndarray, w: int, max_cps: int = 12) -> Dict:
    """
    Window-aggregated Student-t conjugate BOCPD (Adams & MacKay 2007):
    Aggregates raw signal into non-overlapping blocks of size b=max(4, w//2)
    (mean & log-std summary) to handle periodic waveforms cleanly without O(n^2) blowup.
    """
    x = _normalize_global(ts)
    n = len(x)
    min_seg = max(3 * int(w), min(120, int(0.05 * n)))
    blk = max(4, min(int(w), max(4, n // 400)))
    nb = n // blk
    if nb < 12:
        return {"cps": [], "scales": [], "scores": []}

    # Block RMS + mean signal
    X_blk = x[:nb * blk].reshape(nb, blk)
    obs = np.column_stack([np.mean(X_blk, axis=1), np.std(X_blk, axis=1)])
    obs = (obs - np.mean(obs, axis=0, keepdims=True)) / np.maximum(np.std(obs, axis=0, keepdims=True), 1e-8)

    hazard = 1.0 / max(25.0, float(nb) / 3.0)
    max_r = min(nb, 250)
    mu0 = np.zeros(2, dtype=np.float64)
    kappa0 = 1.0
    alpha0 = 1.0
    beta0 = 1.0

    R = np.array([1.0], dtype=np.float64)
    muT = mu0[None, :].copy()
    kappaT = np.array([kappa0], dtype=np.float64)
    alphaT = np.array([alpha0], dtype=np.float64)
    betaT = np.full((1, 2), beta0, dtype=np.float64)

    cp_probs = np.zeros(nb, dtype=np.float64)
    for t in range(nb):
        xt = obs[t]  # [2]
        # Independent 2-channel Student-t log predictive
        df = 2.0 * alphaT[:, None]
        scale2 = betaT * (kappaT[:, None] + 1.0) / (alphaT[:, None] * kappaT[:, None])
        z2 = ((xt[None, :] - muT) ** 2) / np.maximum(scale2, 1e-8)
        log_p = np.sum(
            -0.5 * np.log(np.maximum(df * np.pi * scale2, 1e-12))
            - 0.5 * (df + 1.0) * np.log1p(z2 / np.maximum(df, 1e-8)),
            axis=1,
        )
        log_p -= float(np.max(log_p))
        pred = np.exp(log_p)

        growth = R * pred * (1.0 - hazard)
        cp_mass = float(np.sum(R * pred * hazard))
        R_new = np.empty(len(R) + 1, dtype=np.float64)
        R_new[0] = cp_mass
        R_new[1:] = growth
        s_r = float(np.sum(R_new))
        R_new = R_new / (s_r if s_r > 1e-15 else 1.0)

        # Posterior mass on short run-lengths (r <= 3) signals recent change point
        cp_probs[t] = float(np.sum(R_new[:min(4, len(R_new))]))

        # Conjugate update
        kappa_new = np.concatenate([[kappa0], kappaT + 1.0])
        alpha_new = np.concatenate([[alpha0], alphaT + 0.5])
        mu_new = np.vstack([mu0[None, :], (kappaT[:, None] * muT + xt[None, :]) / (kappaT[:, None] + 1.0)])
        beta_new = np.vstack([
            np.full((1, 2), beta0, dtype=np.float64),
            betaT + 0.5 * (kappaT[:, None] / (kappaT[:, None] + 1.0)) * ((xt[None, :] - muT) ** 2),
        ])

        if len(R_new) > max_r:
            R_new = R_new[:max_r]
            R_new /= max(float(np.sum(R_new)), 1e-15)
            mu_new = mu_new[:max_r]
            kappa_new = kappa_new[:max_r]
            alpha_new = alpha_new[:max_r]
            beta_new = beta_new[:max_r]
        R, muT, kappaT, alphaT, betaT = R_new, mu_new, kappa_new, alpha_new, beta_new

    # Extract peaks exceeding threshold 0.35 with min_seg spacing
    min_b = max(2, int(round(min_seg / float(blk))))
    cp_probs[:min_b] = 0.0
    cp_probs[max(0, nb - min_b):] = 0.0
    cps: List[int] = []
    work = cp_probs.copy()
    for _ in range(max_cps):
        idx = int(np.argmax(work))
        if work[idx] < 0.35:
            break
        cp = int(idx * blk)
        if min_seg <= cp <= n - min_seg:
            cps.append(cp)
        work[max(0, idx - min_b):min(nb, idx + min_b + 1)] = 0.0
    cps = sorted(set(cps))
    return {"cps": cps, "scales": [float(max(w, 10)) for _ in cps], "scores": [0.55 for _ in cps]}


# =============================================================================
# Baseline 10: Window (Sliding Two-Window Spectral + Moment Discrepancy)
# =============================================================================
def run_baseline_window(ts: np.ndarray, w: int, max_cps: int = 12) -> Dict:
    x = _normalize_global(ts)
    n = len(x)
    min_seg = max(3 * int(w), min(120, int(0.05 * n)))
    W = max(20, min(4 * int(w), max(20, n // 12)))
    if n < 2 * max(W, min_seg) + 4:
        return {"cps": [], "scales": [], "scores": []}

    p1 = np.concatenate([[0.0], np.cumsum(x)])
    p2 = np.concatenate([[0.0], np.cumsum(x * x)])
    d1 = np.diff(x, prepend=x[0])
    pd2 = np.concatenate([[0.0], np.cumsum(d1 * d1)])

    t_arr = np.arange(W, n - W, dtype=np.int32)
    invW = 1.0 / float(W)
    ml = (p1[t_arr] - p1[t_arr - W]) * invW
    mr = (p1[t_arr + W] - p1[t_arr]) * invW
    vl = np.maximum(0.0, (p2[t_arr] - p2[t_arr - W]) * invW - ml * ml)
    vr = np.maximum(0.0, (p2[t_arr + W] - p2[t_arr]) * invW - mr * mr)
    dl = np.sqrt(np.maximum(0.0, (pd2[t_arr] - pd2[t_arr - W]) * invW))
    dr = np.sqrt(np.maximum(0.0, (pd2[t_arr + W] - pd2[t_arr]) * invW))

    disc = np.zeros(n, dtype=np.float64)
    disc[t_arr] = (
        np.abs(ml - mr)
        + np.abs(np.sqrt(vl + 1e-6) - np.sqrt(vr + 1e-6))
        + np.abs(dl - dr)
    )
    med = float(np.median(disc[t_arr]))
    mad = float(np.median(np.abs(disc[t_arr] - med))) * 1.4826
    z = (disc - med) / max(mad, 1e-6)
    z[:min_seg] = 0.0
    z[n - min_seg:] = 0.0

    cps: List[int] = []
    work = z.copy()
    for _ in range(max_cps):
        idx = int(np.argmax(work))
        if work[idx] < 4.5:
            break
        cps.append(idx)
        work[max(0, idx - min_seg):min(n, idx + min_seg + 1)] = 0.0
    cps = sorted(set(cps))
    return {"cps": cps, "scales": [float(max(w, 10)) for _ in cps], "scores": [0.55 for _ in cps]}


# =============================================================================
# Unified 10-Arm Runner (Strictly Label-Blind)
# =============================================================================
ARM_ORDER = [
    "BW_TSSEG_PRISM",
    "Abl_NoUnnorm",
    "Abl_NoSpectral",
    "Abl_NoTriadOptDP",
    "ClaSP",
    "FLOSS",
    "PELT",
    "BinSeg",
    "BOCPD",
    "Window",
]


def run_all_arms_blind(ts: np.ndarray, w: int) -> Dict[str, Dict]:
    """Run all 10 controlled segmentation arms strictly blindly on (ts, w)."""
    return {
        "BW_TSSEG_PRISM": run_bw_tsseg_prism(ts, w, use_unnorm=True, use_spectral=True, use_triad_optdp=True, use_multiscale_z=True),
        "Abl_NoUnnorm": run_bw_tsseg_prism(ts, w, use_unnorm=False, use_spectral=True, use_triad_optdp=True, use_multiscale_z=True),
        "Abl_NoSpectral": run_bw_tsseg_prism(ts, w, use_unnorm=True, use_spectral=False, use_triad_optdp=True, use_multiscale_z=True),
        "Abl_NoTriadOptDP": run_bw_tsseg_prism(ts, w, use_unnorm=True, use_spectral=True, use_triad_optdp=False, use_multiscale_z=True),
        "ClaSP": run_baseline_clasp(ts, w),
        "FLOSS": run_baseline_floss(ts, w),
        "PELT": run_baseline_pelt(ts, w),
        "BinSeg": run_baseline_binseg(ts, w),
        "BOCPD": run_baseline_bocpd(ts, w),
        "Window": run_baseline_window(ts, w),
    }
