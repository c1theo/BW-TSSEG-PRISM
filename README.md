# BW-TSSEG-PRISM: Native C++20/OpenMP Multi-View Time-Series Segmentation Across All 75 Official TSSB Benchmarks

Clean-room unsupervised time-series segmentation engine (**BespokeWorks Time-Series Decathlon Capstone Pillar #10**) evaluated strictly blindly across **ALL 75/75 canonical official TSSB benchmarks** (**359,497 total points**, **190 true change points**).

## Headline Results (75/75 Official TSSB Datasets)

| Arm | Mean Covering | Median Covering | Official F1@1% | Strict CP F1@1% | CP Count MAE | Friedman Rk |
|---|---:|---:|---:|---:|---:|---:|
| **BW_TSSEG_PRISM** | 82.53% | 97.33% | 80.49% | 63.83% | 0.77 | 3.39 |
| Abl_NoSpectral | 81.65% | 96.41% | 79.26% | 61.31% | 0.79 | 3.49 |
| Abl_NoUnnorm | 81.07% | 96.57% | 80.16% | 63.19% | 0.81 | 3.67 |
| Abl_NoTriadOptDP | 80.42% | 95.19% | 77.18% | 59.76% | 0.96 | 3.91 |
| ClaSP | 76.12% | 95.48% | 76.86% | 57.08% | 0.97 | 4.41 |
| FLOSS | 53.49% | 50.38% | 55.44% | 23.32% | 2.77 | 6.51 |
| Window | 49.63% | 50.00% | 50.70% | 16.08% | 2.31 | 6.81 |
| BinSeg | 41.22% | 35.76% | 51.58% | 8.62% | 2.51 | 7.65 |
| PELT | 40.63% | 35.85% | 48.63% | 7.46% | 2.95 | 7.61 |
| BOCPD | 40.22% | 38.08% | 28.38% | 12.01% | 6.45 | 7.54 |

- **LOO Split-Conformal Boundary Coverage:** 90% target -> 90.12% (med half-width 211.8 pts); 95% target -> 94.77%.
- **Hostile Ground-Truth Mutation Drift:** Exact `0.000000e+00`.

![BW-TSSEG-PRISM Dashboard](results/tsseg_prism_dashboard.png)
