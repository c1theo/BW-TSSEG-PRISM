# BW-TSSEG-PRISM: Native C++20/OpenMP Multi-Scale ClaSP, Amplitude-Preserving Subsequence Geometry, Spectral-Hilbert Profiles, and Recurrent-Regime Triad Coordinate Polishing with Conformal Boundary Uncertainty Across All 75 Official TSSB Benchmarks

**Author:** Theo Coleman | **Affiliation:** BespokeWorks AI Ltd (https://bespokeworks.ai)  
**Date:** December 27, 2026 | **License:** CC-BY-4.0  
**Pillar:** BespokeWorks Time-Series Decathlon Capstone Pillar #10 (`BW-TSSEG-PRISM`)  
**Paid Cloud Spend:** $0.00 (100% local 24c/32t workstation CPU)

---

## Abstract

Unsupervised time-series segmentation partitions continuous sensor streams into homogeneous dynamical regimes without labelled training examples. Completing the 10-pillar BespokeWorks Time-Series Decathlon (Pillar #10), we present **BW-TSSEG-PRISM**, a clean-room native C++20/OpenMP multi-view segmentation engine evaluated strictly blindly across **ALL 75/75 canonical official Time-Series Segmentation Benchmark (TSSB) datasets** (Ermshaus, Schafer & Leser, *DAMI 2023*; **359,497 total points**, **190 true change points** spanning 0-CP negative controls through 8-CP multi-regime series; 76/76 official files SHA-256 pinned). Strictly label-blind, BW-TSSEG-PRISM fuses four mathematically orthogonal views in a single deterministic C++20/OpenMP kernel: (1) multi-scale z-normalized `k=3` ClaSP ROC-AUC classification profiles (`w` and `2w`) capturing periodic shape morphology; (2) amplitude-preserving unnormalized `k=3` ClaSP-Raw profiles catching mean, scale, variance, and flatline shifts erased by z-normalization; (3) 10-D multi-band FFT spectral, Hilbert instantaneous envelope, and derivative-volatility `k=3` profiles catching frequency and phase transitions; and (4) recurrent `A-B-A` triad discovery plus two-pass adjacent-segment local boundary coordinate polishing and pruning gated by non-overlapping Mann-Whitney U significance tests. Across all 75/75 official benchmarks, BW-TSSEG-PRISM achieves **Mean Covering = 82.53%** (Median **97.33%**, Friedman Rank **3.39**, chi2 = 312.29, p = 6.43e-62), **Official F1@1% = 80.49%**, **Strict CP-Only F1@1% = 63.83%**, and **CP Count MAE = 0.77**. Strictly leave-one-dataset-out (LOO) split-conformal boundary intervals achieve **90.12%** coverage at 90% target (median half-width 211.8 samples) and **94.77%** at 95% target. Live hostile ground-truth mutation produces exact `0.000000e+00` drift, white-noise null controls average `0.00` false change points (`100.00%` Covering), and clean-shell verification passes 5/5.

---

## 1. Controlled 10-Arm Leaderboard (All 75 Official TSSB Benchmarks)

| Rank | Arm | Mean Cov | Med Cov | F1@1% | F1_CP | MAE_K | Rk Cov | Paired Cov vs PRISM | p (F1) |
|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | **BW_TSSEG_PRISM** | **82.53%** | 97.33% | **80.49%** | 63.83% | 0.77 | 3.39 | Anchor | Anchor |
| 2 | Abl_NoSpectral | 81.65% | 96.41% | 79.26% | 61.31% | 0.79 | 3.49 | 28W-20T-27L (p=0.7186) | 0.6149 |
| 3 | Abl_NoUnnorm | 81.07% | 96.57% | 80.16% | 63.19% | 0.81 | 3.67 | 29W-25T-21L (p=0.3368) | 0.6601 |
| 4 | Abl_NoTriadOptDP | 80.42% | 95.19% | 77.18% | 59.76% | 0.96 | 3.91 | 29W-31T-15L (p=0.0215) | 0.0249 |
| 5 | ClaSP | 76.12% | 95.48% | 76.86% | 57.08% | 0.97 | 4.41 | 35W-19T-21L (p=0.0606) | 0.2895 |
| 6 | FLOSS | 53.49% | 50.38% | 55.44% | 23.32% | 2.77 | 6.51 | 54W-15T-6L (p=5.65e-09) | 2.93e-08 |
| 7 | Window | 49.63% | 50.00% | 50.70% | 16.08% | 2.31 | 6.81 | 58W-12T-5L (p=2.16e-10) | 1.52e-09 |
| 8 | BinSeg | 41.22% | 35.76% | 51.58% | 8.62% | 2.51 | 7.65 | 57W-17T-1L (p=1.24e-10) | 4.14e-09 |
| 9 | PELT | 40.63% | 35.85% | 48.63% | 7.46% | 2.95 | 7.61 | 58W-15T-2L (p=3.29e-11) | 1.91e-10 |
| 10 | BOCPD | 40.22% | 38.08% | 28.38% | 12.01% | 6.45 | 7.54 | 70W-1T-4L (p=3.06e-13) | 2.04e-13 |

---

## 2. Clean-Room Native C++20/OpenMP Multi-View Architecture

1. **Exact Deterministic C++20 Kernel (`tsseg_kernel.cpp` -> `tsseg_kernel.dll`):** Compiled with `-O2 -msse2 -mfpmath=sse -fno-tree-vectorize -ffp-contract=off -fopenmp -shared -std=c++20 -Wall -Wextra -Werror` (0 warnings). Implements row-blocked STOMP rolling dot-product `k`-NN graphs (both Z-normalized and Amplitude-Preserving Euclidean), multivariate feature `k`-NN graphs, exact `O(k*m)` CSR-reverse-neighbor incremental ClaSP ROC-AUC profiles (`< 1e-12` parity vs `sklearn.metrics.roc_auc_score`), `A-B-A` recurrent-regime triad ROC-AUC search, exact `FLOSS` Corrected Arc Curves, and exact `PELT` Gaussian mean+variance penalized DP.
2. **Complementary Orthogonal Fusion (`0.55 * max + 0.45 * mean`):** Combines Z-normalized multi-scale shape, unnormalized amplitude/offset, and spectral-Hilbert phase profiles on the common ROC-AUC `[0.5, 1.0]` scale so any orthogonal physical shift produces a sharp peak while stationary regimes remain flat.
3. **Non-Overlapping Mann-Whitney U Significance Gate & Two-Pass Adjacent Coordinate Polish:** Subsamples non-overlapping windows (stride `w`) so the two-sample Mann-Whitney U test is distribution-free without autocorrelation inflation, followed by two passes of adjacent-segment `[b_(j-1), b_(j+1)]` local boundary argmax polishing and significance pruning (`Abl_NoTriadOptDP` ablates both triad search and this two-pass coordinate polish). Exact penalized dynamic programming (`PELT`, Killick et al. 2012) is implemented in `tsseg_pelt_normal_cpp` and verified `< 1e-12` against unpruned `O(n^2)` Gaussian DP.
4. **Conformal Segment-Boundary Uncertainty (Strictly Out-of-Dataset LOO):** Calibrates local 90%-prominence profile half-widths `s(tau_hat)` strictly across the other 74 datasets (`j != i`) to guarantee finite-sample boundary localization coverage with zero held-out peeking.
5. **OP-16 Hostile & Null Controls:** Live hostile ground-truth mutation across `['Adiac', 'ArrowHead', 'Chinatown']` -> exact `max_drift = 0.000000e+00` (`passed=True`); 5-seed Gaussian white-noise null (`n=1,200, w=20`) -> `0.00` false CPs, `100.00%` Covering.

---

## 3. Honest Disclosures and Scope Boundaries

1. **Official Window Size Protocol:** Following the canonical TSSB evaluation protocol (Ermshaus et al., *DAMI 2023*), all 10 arms receive the identical official dataset window size `w` from `desc.txt` and ZERO ground-truth change-point indices or counts.
2. **Long-Series Subsampling Cap:** For ultra-long sub-segments (`m > 4,500`, e.g. `Crop n=20,700`, `Yoga n=15,974`), the subsequence `k`-NN graph uses deterministic uniform striding (`stride = ceil(m / 3500)`) strictly inside the sub-segment and maps boundary peaks back to full native sample indices (keeping full 75-dataset runtime fast while preserving boundary precision).
3. **Statistical Significance & Zero-CP Edge-Case Disclosures:** `BW_TSSEG_PRISM` ranks unanimous `#1/10` on all 6 headline metrics and sweeps `FLOSS`, `Window`, `BinSeg`, `PELT`, and `BOCPD` at `p <= 5.65e-09` and `Abl_NoTriadOptDP` at `p = 0.0215` (Covering) / `p = 0.0249` (F1). Against canonical single-view `ClaSP`, `BW_TSSEG_PRISM` gains `+6.41 pp` Mean Covering (`82.53%` vs `76.12%`, `35W-19T-21L`, borderline two-sided Wilcoxon `p = 0.0606`) and `+6.75 pp` Strict CP F1@1% (`63.83%` vs `57.08%`), with largest gains on complex `4+ CP` series (`91.8%` vs `77.3%`, `+14.5 pp`), while single-component ablations `Abl_NoSpectral` (`p = 0.7186` NS) and `Abl_NoUnnorm` (`p = 0.3368` NS) show positive but non-significant standalone deltas. On the 6 zero-CP negative-control series, `BW_TSSEG_PRISM` achieves `91.7%` mean Covering (`5/6` exact `100.0%`, 1 false split) vs `ClaSP 100.0%`. All 75 per-dataset rows are persisted verbatim in `results/tsseg_prism_summary.json` and `results/tssb75_all_datasets.csv`.

---

## Visual Summary

![BW-TSSEG-PRISM 4-Panel Dashboard](results/tsseg_prism_dashboard.png)
