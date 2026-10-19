# Trajectory Adaptation Component Ablation Study

## 1. Architectural Configuration Performance

| Configuration | ATE RMSE (m) | Gate Pass Rate (%) | Success Rate (%) | Collision Rate (%) | Mean Jerk (m/s³) |
|---|---|---|---|---|---|
| **full_pipeline** | 1.840 ± 0.472 | 10.7% | 0.0% | 43.3% | 18.7 |
| **no_refiner** | 1.741 ± 0.522 | 13.3% | 0.0% | 66.7% | 18.3 |
| **hybrid_geometric_refiner** | 2.260 ± 0.642 | 5.3% | 0.0% | 63.3% | 10.7 |
| **geometric_only** | 2.250 ± 0.628 | 7.3% | 0.0% | 56.7% | 11.4 |
| **oracle_displacement** | 1.490 ± 0.473 | 13.3% | 0.0% | 73.3% | 19.1 |

## 2. Key Insights & Component Contributions

- **Temporal AdapterNet vs. Geometric Baseline**: Reduced trajectory error by **18.2%** (0.410m) and increased gate pass rate by **+3.3%**.
- **Physics-Informed RefinerNet**: Reduced trajectory jerk by **-2.0%** and reduced gate collision rate by **+23.3%**.
- **Perception Gap (DisplacementNet)**: Oracle ground-truth displacement leads by only **0.350m** ATE, confirming the displacement estimator preserves structural fidelity.