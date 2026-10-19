# Adaptive Trajectory Adaptation Benchmark Results

Comparative performance across dynamic environment perturbation levels.

| Level | Method | ATE RMSE (m) | Gate Pass (%) | Success Rate (%) | Collision (%) | Jerk (m/s³) | Latency (ms) |
|---|---|---|---|---|---|---|---|
| **small** | `replay` | 0.934 ± 0.288 | 16.0% | 0.0% | 93.3% | 9.7 | 0.0 |
| **small** | `minsnap_replan` | 0.180 ± 0.113 | 97.3% | 0.0% | 100.0% | 10.5 | 30.0 |
| **small** | `geometric_only` | 1.043 ± 0.294 | 93.3% | 6.7% | 93.3% | 10.6 | 41.2 |
| **small** | `hybrid` | 1.053 ± 0.283 | 93.3% | 0.0% | 100.0% | 10.1 | 54.7 |
| **small** | `full_ml` | 1.177 ± 0.226 | 90.7% | 0.0% | 100.0% | 10.4 | 82.8 |
| **medium** | `replay` | 1.843 ± 0.542 | 6.7% | 0.0% | 66.7% | 9.7 | 0.0 |
| **medium** | `minsnap_replan` | 0.118 ± 0.087 | 88.0% | 0.0% | 100.0% | 9.4 | 23.9 |
| **medium** | `geometric_only` | 2.351 ± 0.718 | 65.3% | 0.0% | 86.7% | 11.6 | 39.4 |
| **medium** | `hybrid` | 2.278 ± 0.709 | 64.0% | 0.0% | 80.0% | 10.6 | 54.7 |
| **medium** | `full_ml` | 1.764 ± 0.451 | 66.7% | 0.0% | 86.7% | 12.5 | 62.9 |
| **large** | `replay` | 3.554 ± 0.956 | 5.3% | 0.0% | 26.7% | 9.7 | 0.0 |
| **large** | `minsnap_replan` | 0.048 ± 0.080 | 76.0% | 0.0% | 93.3% | 8.4 | 10.6 |
| **large** | `geometric_only` | 4.565 ± 1.273 | 25.3% | 0.0% | 46.7% | 10.7 | 31.8 |
| **large** | `hybrid` | 4.482 ± 1.259 | 26.7% | 0.0% | 46.7% | 10.6 | 42.8 |
| **large** | `full_ml` | 2.985 ± 0.779 | 26.7% | 0.0% | 80.0% | 17.2 | 57.5 |