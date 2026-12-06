# MR-VFL replication

Replication of *Mobility Resilient Vehicular Federated Learning: Enhancing Training
Efficiency in Dynamic Environments* (Xiang, Bi, Cai, Zhi — IEEE TMC 25(2), 2026), without SUMO.
The aim is to reproduce the paper's **trends**, not its exact numbers.

**Result:** on FashionMNIST (200 rounds, 3 seeds), the paper's main claims replicate:
- AVFL beats FedAvg under mobility.
- The sigmoid macro schedule gives the best final model.
- MR-VFL beats the synchronous benchmarks.
- MR-VFL schedules the most vehicles in greedy mode.

Some trends do not replicate: the early-round advantage of the macro schedule, first place
against the asynchronous benchmarks, and the lowest training loss.
[`REPLICATION_REPORT.md`](REPLICATION_REPORT.md) gives every claim, its numbers, the figures and the likely reasons.

| Document | What it is |
|---|---|
| [`REPLICATION_REPORT.md`](REPLICATION_REPORT.md) | **Start here.** Final results, claim by claim |
| [`results/runs/iter04/report.md`](results/runs/iter04/report.md) | Final run: all 18 trend checks, tables, Figs. 8, 9, 11, 12, 13 |
| [`docs/PROGRESS.md`](docs/PROGRESS.md) | Method and log of every iteration (iter00-iter04): what changed, why, and what it did |
| [`docs/REVIEW_ROADMAP.md`](docs/REVIEW_ROADMAP.md) | Guide for reviewing the code, file by file, against the paper's equations |
| [`docs/PLAN.md`](docs/PLAN.md) | Original implementation plan and discrepancy notes |
| [`mrvfl.env`](mrvfl.env) | **All parameters.** Section A: values from the paper, with their source. Section B: our assumptions where the paper is silent |
| [Deviations](#deviations-from-the-paper-and-why) (end of this file) | Every place we differ from the paper, and why |

## Setup
```bash
conda create -n mrvfl python=3.11 -y && conda activate mrvfl
pip install -r requirements.txt
pytest -q tests                       # 16 unit tests
python experiments/calibrate_mobility.py   # sojourn times vs. the paper's ranges
```
Datasets (FashionMNIST, EMNIST, CIFAR-10) download to `./data` on first use.

## Changing a parameter
```bash
# edit mrvfl.env, or override per run (no file edit):
python experiments/figures.py fig7 --set SEEDS=0,1,2 LOCAL_EPOCHS=3
ROUNDS=10 python experiments/figures.py fig5            # environment variable also works
```

## Reproducing the figures
| Paper | Command | What it compares |
|---|---|---|
| — | `python experiments/train_scheduler.py` | trains the Mamba actor-critic (Algorithm 2); needed by Figs. 9, 10, 12 |
| Fig. 5 | `python experiments/figures.py fig5` | FedAvg vs AVFL, non-IID 0.1 / 0.7 |
| Fig. 6 | `python experiments/figures.py fig6` | FedAvg vs AVFL, low / high mobility |
| Fig. 7 | `python experiments/figures.py fig7` | AVFL, AVFL-A, FedAvg, FDL-FL |
| Fig. 8 | `python experiments/figures.py fig8` | macro schedules: sigmoid (Eq. 31), linear, constant, FedAvg |
| Fig. 9 | `python experiments/figures.py fig9` | scheduling time / round time / #vehicles, constant & greedy, density 10 & 20 |
| Fig. 10 | `python experiments/fig10_decision_models.py` | Mamba vs LSTM vs Transformer: adaptability + latency (train LSTM/Transformer schedulers first, see the script) |
| Fig. 11 | (uses Fig. 8 runs) | AVFL with vs without macro schedule |
| Figs. 12–13 | `python experiments/figures.py fig12` | MR-VFL vs FedAvg, FDL-FL, FEDDATE-CS, FedBuff, FADAS, FedAsync, PORT |

Plot any figure with `python experiments/plot.py figN`. Everything at once: `bash run_all.sh`.

### Reproducing the final replication run (what the report is based on)
The iteration script trains the Mamba scheduler and runs Figs. 8, 9 and 12 (Fig. 11 and Fig. 13
come from the Fig. 8 and Fig. 12 runs) on FashionMNIST with seeds 0, 1 and 2. It then writes the
plots and the scored `report.md` to `results/runs/<name>/`.
```bash
EXTRA="RL_EPISODES=20" bash run_iteration.sh myrun    # ~12 h on a laptop with 4 workers (WORKERS=4)
python experiments/monitor.py results/runs/myrun      # health check while it runs
python experiments/report.py results/runs/myrun       # re-score / re-plot finished runs
```
Results go to `results/<fig>/` (one CSV per dataset × method × seed), logs to `results/logs/`.

## Project layout
```
mrvfl.env                 all parameters (paper values + assumptions)
mrvfl/
  config.py               loads mrvfl.env (+ env vars, --set overrides)
  fl/                     data + Dirichlet split, CNN/LeNet, local SGD, aggregation
  mobility/grid.py        Manhattan grid + IDM simulator (replaces SUMO), RSU coverage
  mobility/sojourn.py     sojourn-time predictor trained with MAPE (Eq. 3)
  network/channel.py      Eqs. 5-8 (rate, fading, interference), Eq. 6 packet loss
  network/uplink.py       event-driven upload contention (Eq. 8, Eq. 16, waiting time)
  env/fleet.py            vehicles: data, compute (Eq. 4), bandwidth/power (Table I)
  env/vfl_env.py          one FL round = MR-VFL Steps 1-7, soft/hard barrier (Eq. 15)
  core/avfl.py            AVFL: Eq. 21 epochs, amplification α, E_low (Eq. 14)
  core/macro.py           Eq. 31 sigmoid macro schedule (+ linear, constant)
  schedulers/             baselines, Mamba-2 / LSTM / Transformer encoders,
                          actor-critic agent, MR-VFL scheduler (Eqs. 32-34)
  async_fl.py             FedAsync, FedBuff, FADAS, PORT
experiments/              one entry point per figure + plotting + calibration,
                          report.py (scores the paper's trends), monitor.py (checks partial runs)
run_iteration.sh          one full replication iteration (see docs/PROGRESS.md)
results/runs/iterNN/      every iteration's CSVs, plots, logs and report.md (iter04 = final)
docs/                     iteration log, code-review roadmap, original plan
tests/test_mrvfl.py
```

## Deviations from the paper (and why)
1. **No SUMO / OpenStreetMap.** A Python Manhattan-grid simulator with IDM car following
   and 8 road types in a 2.5 km-radius area. A single RSU with coverage radius 120 m
   reproduces the paper's sojourn ranges (Sec. III-A). The Victoria road map is not used.
2. **Sojourn predictor**: MLP with the paper's MAPE objective (Eq. 3) instead of the cited
   wide-deep-recurrent network.
3. **Mamba**: own pure-PyTorch Mamba-2 (SSD) block, because the official package needs CUDA
   (and `mambapy`'s Mamba-2 also imports the CUDA package). Its structure follows the reference
   `mamba_ssm/modules/mamba2_simple.py`: one input projection → causal conv + SiLU on (x, B, C) →
   SSD scan + D skip → gated RMSNorm → output projection. Small differences: one B/C group,
   biases on the projections, simpler Δ initialisation.
4. **Benchmarks** FEDDATE-CS, FADAS, PORT have no public reference code usable here; they
   are re-implemented from their papers' core rules (see the module docstrings).
5. **Unstated values** (E, rounds, K0/Kmax/κ, reward weights, packet loss, ...) are
   assumptions, all in Section B of `mrvfl.env`.
6. **θ_acc,v** (Eq. 34) is measured leave-one-out on a 1,000-sample server validation set.
7. **Fig. 10(a)(b) adaptability score** is described only loosely in the paper; our exact
   reading is in `experiments/fig10_decision_models.py`.
8. **Reduced compute scope (laptop)**: FashionMNIST only for the final run (3 seeds,
   `RL_EPISODES=20`); Fig. 10 not re-run at 200 rounds; `ROUNDS_EMNIST=30` for the per-figure scripts.
   FashionMNIST uses the paper's 200 rounds from iter03 on (iterations 00-02 used 50, which
   covers only the first quarter of the paper's curves and shifts κ2 = 0.3·R).
   Restore with `--set SEEDS=0,1,2 RL_EPISODES=30 ROUNDS_EMNIST=50`.
   `SKIP_EXISTING_RESULTS=true` makes `figures.py` resume an interrupted figure;
   delete the CSVs (or set it to false) to force a re-run.
9. **Speed-only implementation details** (no effect on results): the Mamba causal conv is
   written as a sum of shifted copies (tested equal to depthwise `Conv1d`).
10. **Scheduler training (Algorithm 2)**: an episode is a 10-round slice of an FL run (paper: one
    episode = a whole R_max-round run), 20 episodes = one 200-round run; each run uses a sojourn
    predictor trained on its own road network (`network_seed`).
11. **Additions to the scheduler not written in the paper**: (a) a failure penalty −λ_fail on the
    reward for a scheduled vehicle that fails, with λ_fail learned by dual ascent (our reading of
    Eq. 12 + Theorem V.6); (b) a small L2 penalty on the actor's pre-sigmoid outputs (stops actions
    saturating at 0/1); (c) in greedy mode MR-VFL closes selection when no vehicle can finish
    before T_syn (Sec. VI-F describes the effect, not the rule).
12. **Fairness term** (Eq. 34): n_v counts selections over the last 5 rounds (cumulative e^n overflows).
13. **AVFL amplification** α = 1 + ρ(β − 1) with ρ = 0.8, capped at E / E_low (Eq. 13); the paper gives
    only the bounds (Eq. 13, Corollary V.3), not the formula.
14. **Eq. 15 round end**: a round ends at the N_r-th successful update, otherwise at T_syn.

## Results status: where we match the paper and where we don't
See [REPLICATION_REPORT.md](REPLICATION_REPORT.md) (final run: FashionMNIST, 200 rounds, 3 seeds) and
the per-iteration log in [PROGRESS.md](docs/PROGRESS.md).
