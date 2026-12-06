# Code review roadmap

A guided path through the code, in the order that builds understanding fastest.
Each stop lists: what the file does, which paper equations it implements, what to
check, and a command to see it work. Total ≈ 6–8 hours, spread over 5 sessions.

> Keep the paper open. Every module docstring names the equations it implements,
> and every parameter in `mrvfl.env` names its source (Table I / Sec. / Eq.) or is
> marked as an assumption.

---

## Session 0 — Orientation (30 min)

1. **[README.md](../README.md)**: layout, figure → command table, list of deviations.
2. **[mrvfl.env](../mrvfl.env)**: read it top to bottom.
   - **Section A** must match the paper. Tick each line against Table I and Secs. III, VI.
   - **Section B** holds our assumptions. Note any you disagree with; they can be changed
     without touching code.
3. **[mrvfl/config.py](../mrvfl/config.py)**: about 100 lines. Values are overridden in
   priority order: `--set` beats environment variables, which beat the file.
4. Run the tests: `pytest -q tests` (13 tests, about 10 s).

---

## Session 1 — Federated-learning core (60 min)

Read in this order. These files contain nothing vehicle-specific.

| File | Paper | Check |
|---|---|---|
| [mrvfl/fl/data.py](../mrvfl/fl/data.py) | Sec. VI non-IID Dirichlet | Per-class Dirichlet over vehicles. Vehicles with fewer than 2 samples are topped up from the largest one (an assumption). EMNIST images are transposed upright. |
| [mrvfl/fl/models.py](../mrvfl/fl/models.py) | Sec. VI 2-layer CNN, LeNet | Layer sizes. There's no BatchNorm on purpose, so the flat parameter vector is the whole model. |
| [mrvfl/fl/client.py](../mrvfl/fl/client.py) | Alg. 1 lines 4–10, Eq. 20 | `Δ = y_E − w`. Note the `.clone()`: without it SGD would overwrite the global model. A unit test guards this. |
| [mrvfl/fl/server.py](../mrvfl/fl/server.py) | Alg. 1 line 18, Eq. 1 | `w + Σ q_v Δ_v` with `q_v ∝ D_v`, Σq = 1. |
| [mrvfl/core/avfl.py](../mrvfl/core/avfl.py) | Eqs. 9, 13, 14, 21, 22, Cor. V.3 | **Most important file for AVFL.** Check that `adaptive_epochs` matches Eq. 21, that α < β always holds, and the `e_low` heuristic (Eq. 14 gives no formula, so this is an assumption). |
| [mrvfl/core/macro.py](../mrvfl/core/macro.py) | Eq. 31 | Sigmoid formula, plus the linear and constant schedules used in Fig. 8. |

**Questions to answer:**
- Where would the paper's Eq. 22 multiplication by α happen? Answer: [vfl_env.py](../mrvfl/env/vfl_env.py), `run_round`, the aggregation block, `d.alpha * self.train_vehicle(...)`.
- Why is FedAvg's epoch count not adapted? Because FedAvg ignores mobility: [baselines.py:26](../mrvfl/schedulers/baselines.py#L26).

---

## Session 2 — Vehicular environment (90 min)

This replaces SUMO and models time, which is where the paper's "mobility resilience" lives.

| File | Paper | Check |
|---|---|---|
| [mrvfl/mobility/grid.py](../mrvfl/mobility/grid.py) | Sec. VI (IDM + Manhattan, 2.5 km, 8 road types) | `_idm_accel` (IDM formula), `_maybe_turn` (heading rotation), the re-entry rule that keeps density fixed, and coverage intervals = sojourns. |
| [mrvfl/mobility/sojourn.py](../mrvfl/mobility/sojourn.py) | Eq. 3 | The loss is MAPE and `weight_decay` plays the role of Ω(R). Features are only things the server can observe (Step 2). |
| [mrvfl/network/channel.py](../mrvfl/network/channel.py) | Eqs. 5–8, Table I | Check the dB↔W conversions, path loss −40 dB·d⁻⁴, noise −174 dBm/Hz × B, and Eq. 6 retransmissions (expected vs. sampled). |
| [mrvfl/network/uplink.py](../mrvfl/network/uplink.py) | Eqs. 8, 12 (T_wt), 16 | Event loop in `advance`: FIFO admission under the 50 MHz pool, rates recomputed at every start/finish, and failure at the deadline. |
| [mrvfl/env/fleet.py](../mrvfl/env/fleet.py) | Eq. 4, Table I | δ_v ~ N(mean, var = 20). c_v is set so the average vehicle needs `MEAN_EPOCH_TIME_S` per epoch. |
| [mrvfl/env/vfl_env.py](../mrvfl/env/vfl_env.py) | Sec. V-A Steps 1–7, Eq. 15 | **Most important file overall.** Read `run_round` with the paper's Fig. 3 beside you. |

**Things to check in `run_round`:**
- Decisions are made in time order: vehicles present at the start first, then arrivals.
- A vehicle's timeline is download → E_v epochs → wait for its slot → upload.
- The soft barrier: the N_r-th success, or everyone resolved, or the hard barrier.
- Decisions made after the barrier are discarded.
- SGD only runs for updates that are actually aggregated. This is equivalent, because failed work never reaches the server.
- θ_acc,v is computed leave-one-out (an assumption; see the README deviations).

**See it work:**
```bash
python experiments/calibrate_mobility.py                 # sojourn ranges vs paper targets
python -c "
from mrvfl.config import load_config; from mrvfl.env.vfl_env import VFLEnv
from mrvfl.schedulers.baselines import FixedRuleScheduler
cfg = load_config().replace(ROUNDS=50)
for s in ['fedavg', 'avfl']:
    print(s, VFLEnv(cfg, 'fmnist', 0).run_round(FixedRuleScheduler(cfg, s)))"
```
FedAvg should lose more vehicles (`n_success < n_scheduled`) than AVFL.

---

## Session 3 — Schedulers and baselines (90 min)

| File | Paper | Check |
|---|---|---|
| [mrvfl/schedulers/base.py](../mrvfl/schedulers/base.py) | Alg. 2 line 14, Sec. VI-F | The constant, greedy and macro selection modes. |
| [mrvfl/schedulers/baselines.py](../mrvfl/schedulers/baselines.py) | Sec. VI-B benchmarks | FedAvg, AVFL, AVFL-A, FDL-FL, AVFL+filter, FEDDATE-CS (surplus selection). |
| [mrvfl/schedulers/encoders.py](../mrvfl/schedulers/encoders.py) | Ref. [38] Mamba-2 | `ssd_scan` is exact against the naive recurrence (unit test). Also the LSTM and Transformer encoders for Fig. 10. |
| [mrvfl/schedulers/agent.py](../mrvfl/schedulers/agent.py) | Sec. V-C-2, Fig. 4 | Actor: Mamba 4×256 → 4 sigmoid outputs. Critic: Mamba 3×128 with the action as an extra token → Q. Uses replay memory, DDPG-style updates and soft targets. |
| [mrvfl/schedulers/mrvfl.py](../mrvfl/schedulers/mrvfl.py) | Eqs. 12–14, 17, 19b, 32–34, Thm. V.6 | **Core of MR-VFL.** See the checklist below. |
| [mrvfl/async_fl.py](../mrvfl/async_fl.py) | Sec. VI-H | The four async server rules, and how a "round" is defined for plotting. |

**Checklist for `mrvfl.py`:**
- `build_state`: does each feature correspond to Eq. 32 (V_t, ST_t, w(r), B_t, T_t, r)?
- `decode`: are the slot bounds Eqs. 9/12 and 19b? Is α ≤ min(E/E_low, β), as Eq. 13 and Corollary V.3 require?
- `on_round_end`: does the reward match Eq. 34 term by term? x_v = 1 only on success (Eq. 11). Check the fairness dual variable λ.
- The transition chain: (s, a, r, s′) uses the next decision's state, and the episode end is terminal.

---

## Session 4 — Experiments and results (60 min)

| File | What |
|---|---|
| [experiments/common.py](../experiments/common.py) | Method spec strings (`avfl:macro:sigmoid`), `run`, per-dataset round counts |
| [experiments/train_scheduler.py](../experiments/train_scheduler.py) | Algorithm 2 |
| [experiments/figures.py](../experiments/figures.py) | Figs. 5–9, 11, 12/13. Each figure is one short generator listing (dataset, method, overrides). |
| [experiments/fig10_decision_models.py](../experiments/fig10_decision_models.py) | Adaptability score (our reading of a vague description) and latency scaling |
| [experiments/plot.py](../experiments/plot.py) | Plots |

**Compare with the paper (trends, not exact numbers):**

| Figure | Expected trend |
|---|---|
| 5 | AVFL > FedAvg, with a bigger gap at non-IID 0.1 |
| 6 | AVFL under high mobility ≈ FedAvg under low mobility |
| 7 | AVFL > AVFL-A ≈ FedAvg ≈ FDL-FL |
| 8 / 11 | Sigmoid macro schedule converges faster early than linear and constant |
| 9 | MR-VFL has the shortest round time, and the most vehicles in greedy mode |
| 10(c) | Mamba decision time grows roughly linearly with the number of vehicles |
| 12 / 13 | MR-VFL ≥ the asynchronous methods in accuracy |

Where a trend does not reproduce, look first at the Section B assumptions most likely
to drive it: `MEAN_EPOCH_TIME_S`, `RSU_COVERAGE_RADIUS_M`, `LOCAL_EPOCHS`, the
`REWARD_*` weights and `MACRO_*`.

---

## Paper → code index

| Paper | Code |
|---|---|
| Eq. 1, Alg. 1 l.18 | `fl/server.py::aggregate` |
| Eq. 2/20, Alg. 1 l.4–10 | `fl/client.py::local_train` |
| Eq. 3 | `mobility/sojourn.py::SojournPredictor._train` |
| Eq. 4 | `env/fleet.py::make_fleet` (epoch_time) |
| Eqs. 5, 7, 8 | `network/channel.py::rate_bps`, `channel_gain`, `fading_power` |
| Eq. 6 | `network/channel.py::expected_tx_bits`, `sampled_tx_bits` |
| Eq. 9 | `core/avfl.py::usable_time` |
| Eq. 10 (Poisson arrivals) | emerges from the mobility model: `mobility/grid.py` |
| Eqs. 11/19 objective | reward in `schedulers/mrvfl.py::on_round_end` |
| Eq. 12 (incl. T_wt) | `schedulers/mrvfl.py::decode` (planning) and `network/uplink.py` (actual waiting) |
| Eq. 13, Cor. V.3 | `core/avfl.py::amplification`, `schedulers/mrvfl.py::decode` |
| Eq. 14 | `core/avfl.py::e_low` |
| Eq. 15 | `env/vfl_env.py::run_round` (Step 7 block) |
| Eq. 16 | `network/uplink.py::_admit` |
| Eq. 17 | `schedulers/mrvfl.py::on_round_end` (dual variable) |
| Eq. 18 | `env/vfl_env.py::converged` |
| Eq. 19b | `schedulers/mrvfl.py::decode` (`latest`) |
| Eq. 21 | `core/avfl.py::adaptive_epochs` |
| Eq. 22 | `env/vfl_env.py::run_round` (`d.alpha * ...`) |
| Eq. 31 | `core/macro.py::sigmoid_k` |
| Eqs. 32–34 | `schedulers/mrvfl.py::build_state`, `decode`, `on_round_end` |
| Alg. 1 | `core/avfl.py` + `env/vfl_env.py::run_round` |
| Alg. 2 | `experiments/train_scheduler.py` + `schedulers/mrvfl.py` |
| Theorems V.1–V.7 | theory only; nothing to implement (Thm. V.6's primal-dual idea is used for Eq. 17) |
