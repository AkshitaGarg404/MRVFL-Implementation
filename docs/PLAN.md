# MR-VFL replication plan and status

Paper: Xiang, Bi, Cai, Zhi, *Mobility Resilient Vehicular Federated Learning*, IEEE TMC 25(2), 2026.

**Scope decisions**
- No SUMO. Mobility comes from a Python Manhattan grid with IDM speeds, calibrated to the paper's sojourn ranges.
- Results are judged on trends and relative gaps between methods. Many values are unstated, so exact numbers are not expected to match.
- Every parameter is in `mrvfl.env`, which separates paper values from assumptions.

| # | Phase | Status |
|---|-------|--------|
| 0 | Environment (conda `mrvfl`, PyTorch + MPS) | done |
| 1 | FL core: data, models, local SGD, aggregation, AVFL rules | done |
| 2 | Grid mobility, sojourn predictor, channel and contention, round engine with barriers | done |
| 3 | AVFL experiments (Figs. 5–7) | done (first pass) |
| 4 | Macro scheduling (Figs. 8, 11) | done (first pass) |
| 5 | Mamba actor-critic scheduler (Algorithm 2) | done (15 episodes per encoder) |
| 6 | Scheduler experiments (Figs. 9, 10) | done (first pass) |
| 7 | Async benchmarks and full comparison (Figs. 12, 13) | done (first pass) |
| 8 | Multi-seed runs and results-vs-paper write-up | next: fix discrepancies below first |

See [README.md](../README.md) for the deviations from the paper and [REVIEW_ROADMAP.md](REVIEW_ROADMAP.md) for the code review.

## Open discrepancies after the first full pass (seed 0, reduced scope)
| Fig. | Paper says | We get | First suspect |
|---|---|---|---|
| 5, 7 | AVFL beats FedAvg | Not a tuning issue. EMNIST dir0.1, mean of last 5 rounds, 2 seeds: FedAvg 86.4, ρ=0 (AVFL-A) 85.8, ρ=0.25 82.8, ρ=0.5 75.3, ρ=0.8 70.6. Measured cause: 5 epochs give only 1.7× the update of 1 epoch (Eq. 22 assumes 5×), so α=β overshoots by 2.4× | Eq. 22's linear premise fails on small skewed local data (~460 samples, 1–2 classes per vehicle) |
| 6 | AVFL more robust at high mobility | EMNIST high mobility: AVFL 77.0 vs FedAvg 87.3 | same as above |
| 8, 11 | sigmoid macro best | constant > sigmoid/linear on FMNIST and CIFAR | `MACRO_K0=10` starts with too few vehicles; plotted per round, not per wall-clock time |
| 9 | MR-VFL shortens rounds | MR-VFL ≈ AVFL-filter in round time; most successes in greedy mode | reward/time weight `REWARD_C1` |
| 10(a,b) | Mamba most adaptable | FIXED bug (bandwidth request > server pool blocked the upload queue). Now all ≈0.89–0.92: LSTM 0.90/0.92, Mamba 0.89/0.91, Transformer 0.89/0.90 (density 10/20) | schedulers barely trained: all three always select every vehicle, so they look alike |
| 10(c) | Mamba fastest | Transformer fastest; Mamba beats LSTM from n≥400 | no fused CUDA kernel on a Mac (expected) |
| 12 | MR-VFL beats all | Best sync method on CIFAR (46.0), but FedAsync higher (48.4 CIFAR, 92.8 EMNIST); FADAS diverged on CIFAR (10.0) | async step sizes; FADAS LR |
| all | fairness Eq. 17 active | dual λ stays 0 | `FAIRNESS_GAMMA=200` never binds |

Note: compare methods on the mean of the last 5 rounds, not the last round; under non-IID 0.1 single rounds swing by 10–25 points.

### Update: Eq. 13 cap fixed (α <= E/E_low), FashionMNIST dir0.1, 3 seeds, mean of last 5 rounds
FedAvg 65.8 ± 1.6 · AVFL ρ=0.8 64.7 ± 2.2 · AVFL-A 63.7 ± 2.4 · AVFL ρ=0.25 63.4 ± 2.3 · FDL-FL 60.1 ± 2.0.
The cap removed AVFL's collapse: AVFL ρ=0.8 is now level with FedAvg and slightly above AVFL-A; FDL-FL is clearly worst.
The paper's ~10-point AVFL gain is still not reproduced. Results: results/v2/tuning/.
