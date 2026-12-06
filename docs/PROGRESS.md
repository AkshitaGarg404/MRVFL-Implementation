# Trend replication on FashionMNIST: progress log

Goal: reproduce the **trends** (not the exact values) the paper states for Figs. 8–13,
on FashionMNIST, with every run, change and outcome recorded here.

## Protocol
1. **Run** an iteration: `bash run_iteration.sh iterNN`. It trains the Mamba scheduler, runs
   Figs. 8, 9, 11, 12, 13 (3 seeds each) and writes figures, CSVs, `metrics.json` and
   `report.md` to `results/runs/iterNN/`. Fig. 10 needs all three schedulers trained, so it
   runs only once the other trends hold (`FIG10=1`).
2. **Score** it against the trend checklist below (done automatically by `experiments/report.py`).
3. **Diagnose** each failed trend in the code and make a change. Every change must have a
   reason that comes from the paper or from a bug, not from "it made the plot better".
4. **Keep or revert:** if the new iteration passes fewer checks, or the trends it was aimed at
   do not improve, the change is reverted (`git revert`), and that attempt stays logged here.
5. **Stop rule:** at most 3 justified attempts per trend. A trend that still fails is
   reported as *not replicated*, with the evidence for why.

Every iteration is one git commit, recorded in `results/runs/iterNN/commit.txt`.

## How results are compared
- **final** = mean test accuracy of the last 5 rounds; **early** = mean over rounds 1–20
  (the paper discusses accuracy "within 20 rounds"). Both are averaged over seeds 0, 1, 2.
  Single rounds swing by 10–25 points under non-IID 0.1, so the last round alone is not used.
- Curves show the seed mean (3-round moving average) with a ±1 std band.

## Trend checklist (from the paper's text, Sec. VI-F to VI-H)
| Fig. | Trend |
|---|---|
| 8 | Sigmoid macro schedule beats linear, constant and FedAvg: early (rounds 1–20) and final |
| 9 (a–c) | Constant selection (20/round), both densities: MR-VFL has the shortest round time, schedules faster than FEDDATE-CS and AVFL+filter, and reliably reaches the 20 required updates |
| 9 (d–f) | Greedy selection, both densities: MR-VFL has the shortest round time, completes selection fastest, and schedules the most vehicles successfully |
| 10 | Mamba scheduler has the highest adaptability score; Mamba decision time scales best (expected miss: no CUDA kernels on a Mac) |
| 11 | AVFL with macro scheduling beats AVFL without it |
| 12 | MR-VFL has the highest final accuracy of all 8 methods |
| 13 | MR-VFL converges fastest (lowest training loss over all rounds) |

## Summary
| Iteration | Commit | What changed | Checks passed | Kept? |
|---|---|---|---|---|
| first pass (old) | d755410 | before this protocol; 1 seed, EMNIST/CIFAR for Fig. 12 | 4 / 20 | — |
| iter00 | 82521cb | baseline, no MR-VFL (training stopped) | 1 / 3 (+1 added: pass) | baseline |
| iter01 | 2cd91c9 | scheduler fixes, fidelity review (FADAS, FedBuff, bandwidth, training loss) | 6 / 18 | kept |
| iter02 | f8da436 | road-network sojourn predictor, strict Eq. 15, partial-run monitor | 9 / 18 | kept |
| iter03 | e9e43c9 | paper's 200 rounds (Fig. 8 / 11 only; Figs. 9, 12 from iter02) | 9 / 18 | kept (paper value; Fig. 8 final ordering now matches) |
| iter04 | fa41847 | Figs. 9, 12, 13 at 200 rounds, Mamba retrained (20 episodes) | 7 / 18 | final run (see REPLICATION_REPORT.md) |

---

## Iteration log

### iter00: baseline (commit 82521cb), baselines only
Purpose: score the code as it was. Its Mamba training was stopped after 1–2 episodes because the
scheduler defects below were already known, so iter00 has **no MR-VFL results**. Its FedAvg / AVFL /
macro runs (Figs. 8, 9) are reused by iter01, whose changes do not touch those methods.

**Results** ([report](../results/runs/iter00/report.md)): 1 / 3 scoreable checks passed (+1 added check, see below).

| Check | Result | Numbers (3 seeds) |
|---|---|---|
| Fig. 8: sigmoid best final | PASS | sigmoid 67.4, linear 66.5, FedAvg 65.8, constant 64.7 |
| Fig. 8: sigmoid best early (rounds 1–20) | FAIL | FedAvg 40.9, constant 38.9, sigmoid 36.8, linear 34.1 |
| Fig. 8: sigmoid beats linear early (added) | PASS | 36.8 vs 34.1 |
| Fig. 11: macro beats no macro, early and final | FAIL | final 67.4 vs 64.7 ✓, early 36.8 vs 38.9 ✗ |

Checklist note: the "best early" check is stricter than the paper's text, whose early-stage example
compares sigmoid only with linear ("10% higher within 20 rounds compared to the linear increasing
strategy"). That paper-worded check was added as a separate row; the strict one stays.

Diagnosis of the early-round failures: with K0 = 10, κ2 = 0.3·R = 15, κ1 = 0.1 the sigmoid aggregates
about 14 updates per round at r = 0 and passes 20 only at r = 15, while "constant" and FedAvg use 20
from round 1. Under non-IID 0.1, fewer updates per round means slower progress per round, so the
early check fails by construction. The paper's argument (Theorem V.4) is that fewer vehicles converge
faster; in our simulation that does not hold per round. Candidate for a later iteration (macro
parameters are unstated in the paper); not changed in iter01, which targets the scheduler.

### iter01: scheduler fixes + paper-fidelity review (commits ca9b848, 2bf9795, efe9a88)
Code review against the paper before the run. Every change, with its reason:

| # | Change | Reason (paper / bug) | Affects |
|---|---|---|---|
| 1 | Reward −λ_fail for a vehicle that was scheduled but failed (was 0) | Eq. 12 sojourn constraint; Theorem V.6 handles constraints (12)–(17) with Lagrange multipliers. With reward 0, selecting every vehicle was free, so the scheduler always selected | MR-VFL |
| 2 | λ_fail learned by dual ascent (start 0.5, target failure rate 5%) | Theorem V.6 primal-dual updates, as already used for fairness (Eq. 17) | MR-VFL |
| 3 | Small L2 penalty on the actor's pre-sigmoid outputs | Bug: actions saturated at exactly 0/1 (Transformer output [1,0,0,0] always), so the policy stopped learning | MR-VFL |
| 4 | Training: one FL run carried across 10-round episodes (was: fresh model with a random round index) | Bug: the round index in the state (Eq. 32) did not match the model's training state | MR-VFL |
| 5 | MR-VFL ends the selection window once no vehicle can finish before T_syn | Sec. VI-F: in greedy mode the benchmarks hit the 1000 s limit while MR-VFL cuts ~10% per round; our engine made that impossible | MR-VFL (Fig. 9) |
| 6 | MR-VFL bandwidth b_v capped at the vehicle's own Table-I bandwidth | Bug: MR-VFL could give a 12 MHz vehicle 30 MHz, an unfair advantage over the benchmarks | MR-VFL |
| 7 | Fig. 13 plots training loss (fixed 5,000-sample training subset), not test loss | Paper: "training loss" | Fig. 13 |
| 8 | FADAS: ε of the AMSGrad step 1e-8 → 1e-3. Server LR check (30 rounds, seed 0, last-5 acc): 0.001 → 48.8%, 0.003 → 55.0%, **0.01 → 61.7%**, so the existing 0.01 is kept | Bug: FADAS diverged to 10% (chance level). ε ≈ 1e-3 is standard for adaptive federated optimisers (Reddi et al. 2021) | FADAS |
| 9 | FedBuff: each update scaled by 1/√(1+staleness) | FedBuff paper's staleness function; was missing | FedBuff |

Not changed, but deviations to note: episodes are 10-round chunks of an FL run (paper: one episode =
R_max rounds, i.e. a whole run; too slow here); fairness counts n_v over the last 5 rounds (paper:
cumulative; e^n would overflow).
Reused: Figs. 8, 9 non-MR-VFL runs from iter00. Fig. 12 fully re-run (changes 7–9).

**Results** ([report](../results/runs/iter01/report.md)): 6 / 18 checks passed (Fig. 10 not run).

| Fig. | Outcome |
|---|---|
| 8 / 11 | unchanged from iter00 (reused runs): final PASS, sigmoid > linear early PASS, best-early FAIL, Fig. 11 FAIL |
| 9 constant | MR-VFL schedules faster than FEDDATE-CS and AVFL+filter (PASS, both densities); shortest round time FAIL (FedAvg 287 s vs MR-VFL 554 s at density 20); reaches 20 updates FAIL (17.6) |
| 9 greedy | MR-VFL ends rounds before T_syn (PASS, both densities, 990 / 994 s vs 1000 s); selection speed and vehicle count FAIL by small margins |
| 12 / 13 | FAIL by a hair: FedAsync 69.0 vs MR-VFL 68.5. **Seeds 0 and 1 had MR-VFL first (72.6, 70.7); seed 2 dragged it down (62.2)** |
| training | failure rate fell from ~6% to 1–2% over 15 episodes; 98.6% of required updates arrived (changes 1–2 work) |

**Diagnosis 1 (bug): the sojourn predictor learned on different roads than the live run.**
On seed 2 MR-VFL rejected 695 vehicles as infeasible (seed 0: 49), with the same traffic volume.
The predictor predicted 2% of the true sojourn on seed 2 (seeds 0, 1: 93–96%), although its own
test MAPE was 4%. Cause: only the two roads through the RSU's 120 m coverage matter, and their
road types are drawn from the seed; the predictor's history trace used another seed, i.e. other
roads (seed 2: max 41 km/h in training, up to 128 km/h live). The same mismatch existed in
scheduler training (predictor from seed 0, episodes on seeds 1000+). This hit every method
that uses the predictor (AVFL family, FEDDATE-CS, MR-VFL) on affected seeds.

**Diagnosis 2 (paper fidelity): Eq. 15 not followed.** The round ended as soon as every scheduled
vehicle had finished or failed, even with fewer than N_r updates; Eq. 15 says the round then runs
to the hard barrier T_syn. This rewarded methods that fail fast (FedAvg: ~12 of 20 updates, but
the shortest rounds), which is why FedAvg "won" Fig. 9 round time.

Kept (no revert): every change targets a bug or the paper's text, and MR-VFL improved on the seeds
not hit by the predictor bug.

### iter02: road-network predictor + strict Eq. 15 + partial-run monitor
| # | Change | Reason | Affects |
|---|---|---|---|
| 1 | Sojourn predictor trained on other vehicles on the **same road network** as the live run (`network_seed`) | Bug (diagnosis 1); Eq. 3 trains on routes "in the road network" | all predictor users |
| 2 | Scheduler training uses each FL run's own predictor | same bug in training | MR-VFL |
| 3 | Every run logs `pred_ratio` (median predicted / true sojourn on its own traffic) | catch predictor problems early | all |
| 4 | Eq. 15 enforced: fewer than N_r updates → round lasts until T_syn | paper fidelity (diagnosis 2) | all synchronous methods |
| 5 | MR-VFL's predictive early close only in greedy mode (no fixed N_r there) | with a fixed N_r, Eq. 15 decides | MR-VFL |
| 6 | `experiments/monitor.py --watch`: checks partial results every 10 min (predictor health, not learning, NaN, scheduling collapse, seed outliers, tracebacks) | user request: catch errors early | tooling |

Everything is re-run (round timing changes for all methods), and Mamba is retrained.

Predictor check after change 1 (median predicted / true sojourn on each run's own traffic; was 0.02
on seed 2 before): every value is between 0.95 and 1.01.

| density | seed 0 | 1 | 2 | 1000 | 1001 | 1002 |
|---|---|---|---|---|---|---|
| 10 | 0.95 | 1.00 | 0.99 | 0.98 | 0.98 | 0.99 |
| 20 | 1.01 | 0.99 | 0.99 | 1.00 | 0.98 | 1.01 |

Monitor during the run: two warnings, both false alarms, and the rules were fixed (commits after
a8cbf8f): FedAvg losing updates under mobility is expected (that is the paper's motivation), so the
update-loss rule now skips FedAvg; FDL-FL oscillates (std over its last 10 rounds ≈ 0.13), so the
seed-outlier gap now scales with a run's own late-round spread.

Scheduler training (15 episodes): failure rate 2-8% (target 5%), success rate 92-98%; the last
episode had 98% success and 2% failures. The accuracy term of the reward is still small next to the
time term (|θ| ≈ 0.11 vs 0.64).

**Results** ([report](../results/runs/iter02/report.md)): **9 / 18** (iter01: 6 / 18), so the changes are kept.

| Fig. | Outcome |
|---|---|
| 12 | **MR-VFL has the highest final accuracy** (PASS; 69.9 vs FedAsync 69.0, FEDDATE-CS 68.6, FedAvg 65.8, FADAS 65.7, PORT 63.9, FedBuff 62.5, FDL-FL 58.9). In iter01 seed 2 broke this; that seed is fixed |
| 13 | FAIL by a small margin: mean training loss FEDDATE-CS 1.148 vs MR-VFL 1.182; MR-VFL has the lowest *final* loss (0.755) |
| 9 greedy | **all 6 checks PASS** (MR-VFL: most vehicles 24.0 / 46.4, fastest selection, rounds end before T_syn) |
| 9 constant | 1 / 6: MR-VFL schedules faster than FEDDATE-CS and AVFL+filter at density 20; round time and "reaches 20" fail (18.2 / 18.5 of 20 updates; FEDDATE-CS over-selects 20 % extra and reaches 20.0 at density 20) |
| 8 / 11 | sigmoid > linear early PASS; others FAIL: all four curves lie within one another's seed bands (final: linear 69.3, sigmoid 66.6, constant 66.1, FedAvg 65.8) |

**Diagnosis for iter03 (Figs. 8 / 11).** The paper's own figure images (extracted from the PDF) show
that **every accuracy figure (Figs. 7, 8, 11, 12, 13) runs 200 rounds**, not the 50 we used
(README deviation #8 said "curves span ~20-50 rounds"; that was wrong). R also defines the
schedule itself: κ2 = 0.3·R, and Eq. 22's E_low ramps with r/R. With R = 200 the sigmoid stays near
K0 = 10 for the first ~40 rounds and passes 20 vehicles only at r ≈ 60; the paper's Fig. 8(a)
separates the curves between rounds ~15 and ~100 and the final ordering is visible only after
r ≈ 100. Over 50 rounds we were looking at the first quarter of the paper's experiment.

> **Incident (Dec 5, 17:02): datasets deleted, then restored.** The iter01 worktree's `data`
> symlink was committed by mistake (`.gitignore` had `data/`, which does not match a symlink).
> Fast-forwarding `main` replaced the ignored `data/` folder with that symlink. Fixed in c5110f7
> (`.gitignore` now says `data`). FashionMNIST was re-downloaded, CIFAR-10 restored from the
> md5-verified archive, EMNIST re-downloaded. No results were affected: the running Mamba
> training had the data in memory, and the first Fig. 12 launch failed before any run started.

### iter03: the paper's 200 rounds for Figs. 8 / 11
| # | Change | Reason | Affects |
|---|---|---|---|
| 1 | `ROUNDS_FMNIST` 50 → 200 | Paper: the x-axis of Figs. 7, 8, 11, 12 and 13 runs to 200 rounds (checked on the figure images in the PDF). R also sets κ2 = 0.3·R in Eq. 31 and the E_low ramp | everything with R |
| 2 | `run_iteration.sh` takes `FIGS=...` to run a subset of figures | compute: a 200-round run takes ~1.5 h under load | tooling |

Schedules at R = 200 (vehicles per round): r = 0 / 20 / 40 / 60 / 80 / 100 / 150 → sigmoid 10 / 10 / 12 / 20 / 28 / 30 / 30,
linear 10 / 12 / 14 / 16 / 18 / 20 / 25, constant 20.

Scope: only Fig. 8 (which also gives Fig. 11) is re-run at 200 rounds, 3 seeds. Figs. 9, 12, 13 are
copied unchanged from iter02 (50 rounds) so the report stays complete; they are re-run at 200 rounds
(with Mamba retrained for R = 200) in a later iteration. The checklist is not changed (early is still
rounds 1-20, the paper's wording); decided before the run.

**Results** ([report](../results/runs/iter03/report.md)): 9 / 18, same count as iter02, but a different
Fig. 8 picture. Accuracy averaged over 3 seeds, by round window:

| method | r 1-20 | r 21-60 | r 61-100 | r 101-200 | final (last 5) |
|---|---|---|---|---|---|
| AVFL (sigmoid) | 33.9 | 58.5 | **71.1** | **76.3** | **77.9** |
| AVFL (linear) | 34.6 | 58.3 | 70.0 | **76.3** | 76.9 |
| AVFL (constant) | 39.0 | 60.7 | 70.4 | 75.4 | 76.8 |
| FedAvg | **42.9** | **64.0** | 70.1 | 74.5 | 74.9 |

| Check | iter02 (50 rounds) | iter03 (200 rounds) |
|---|---|---|
| Fig. 8 sigmoid best final | FAIL (linear 69.3 > sigmoid 66.6) | **PASS** (77.9 vs 76.9 / 76.8 / 74.9) |
| Fig. 8 sigmoid > linear early (r 1-20) | PASS (38.1 vs 37.6) | FAIL (33.9 vs 34.6) |
| Fig. 8 sigmoid best early | FAIL | FAIL |
| Fig. 11 macro > no macro, early and final | FAIL | FAIL (final ✓ 77.9 vs 76.8, early ✗) |

Reading: from round ~60 on, the paper's ordering appears (sigmoid ≥ linear > constant > FedAvg),
and every AVFL variant ends above FedAvg, as in Fig. 8(a). The sigmoid-vs-linear early flip is noise:
at R = 200 both use 10-12 vehicles in rounds 1-20 (std 2-4 points). What remains wrong is the first
~60 rounds: methods that aggregate **more** vehicles early (FedAvg and constant: 20 selected) learn
faster per round than the macro schedules (10). The paper claims the opposite (Theorem V.4: fewer
vehicles converge faster). Also FedAvg leads AVFL-constant early although both select 20 — so
AVFL's partial updates (fewer epochs, amplified by α) learn less per round early on than FedAvg's
full-E updates from the vehicles that finish. Kept: R = 200 is the paper's value and fixes the final
ordering.

### iter04: Figs. 9, 12, 13 at the paper's 200 rounds (final replication run)
| # | Change | Reason | Affects |
|---|---|---|---|
| 1 | Figs. 9, 12, 13 re-run at R = 200 (iter03 only re-ran Fig. 8) | paper's x-axis is 200 rounds | all |
| 2 | Mamba scheduler retrained at R = 200 with `RL_EPISODES=20` (20 × 10-round episodes = one full 200-round run) | the round index r is part of the state (Eq. 32); with 15 episodes the scheduler would never see rounds 150-199 | MR-VFL |

Fig. 8 / 11 copied from iter03 (already at 200 rounds). Checklist unchanged. Per the user's decision,
this is the last tuning-free replication run: trends that still fail afterwards are reported as not
replicated, with the diagnosis, rather than chased further.

Scheduler training: 20 episodes, failure rate 2-8%, last episode success 93% / failure 7%.

**Results** ([report](../results/runs/iter04/report.md)): **7 / 18**. Compared with iter03, whose Figs. 9, 12 and 13 were 50-round runs:

| Check | 50 rounds | 200 rounds |
|---|---|---|
| Fig. 12 MR-VFL best final | PASS (69.9 vs FedAsync 69.0) | FAIL (FADAS 80.8, MR-VFL 79.5, FedAsync 79.1; the two lead in turn and are tied over rounds 51-175) |
| Fig. 13 lowest mean training loss | FAIL (FEDDATE-CS 1.148 vs 1.182) | FAIL (FEDDATE-CS 0.764, FedAvg 0.810, MR-VFL 0.817) |
| Fig. 9 greedy, density 10, selection fastest | PASS (948.3 vs 948.6) | FAIL (952.0 vs FEDDATE-CS 943.7) |
| other Fig. 9 checks | same outcome | same outcome |

The lower count is not a regression in the code. The 50-round checks were taken early in the paper's
200-round experiment, and at 200 rounds three margins of under 1 point or about 8 s flipped.
These are the final results. The claim-by-claim summary is in [REPLICATION_REPORT.md](../REPLICATION_REPORT.md).
