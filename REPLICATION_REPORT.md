# Replication report: Mobility Resilient Vehicular Federated Learning (Xiang et al., IEEE TMC 2026)

**Goal:** reproduce the paper's *trends* (not its exact numbers) without SUMO.
**Final run:** [iter04](results/runs/iter04/report.md). It covers Figs. 8, 9, 11, 12 and 13 on
FashionMNIST at the paper's 200 rounds, with 3 seeds (0, 1, 2). Figs. 8 and 11 come from iter03,
which used the same code and settings. Each iteration and its fixes are logged in
[PROGRESS.md](docs/PROGRESS.md). Deviations from the paper are listed in [README.md](README.md#deviations-from-the-paper-and-why).

- *Final* = mean accuracy of the last 5 rounds. *Early* = mean accuracy over rounds 1-20.
  Both are averaged over the 3 seeds.
- The trend checklist was taken from the paper's text and fixed before the runs: 7 / 18 checks pass.
- Several checks fail by only a few seconds or tenths of a point. The tables below group the checks into the claims they test.

## Summary

| Paper claim | Status |
|---|---|
| AVFL mitigates mobility: every AVFL variant beats FedAvg | **Replicated** |
| The sigmoid macro schedule (Eq. 31) gives the best final model | **Replicated** |
| The sigmoid macro schedule converges fastest early (Figs. 8 and 11) | Not replicated |
| MR-VFL beats the synchronous benchmarks (FedAvg, FDL-FL, FEDDATE-CS) in accuracy | **Replicated** |
| MR-VFL beats *all* benchmarks, including the asynchronous ones (Fig. 12) | Not replicated (2nd of 8) |
| MR-VFL has the lowest training loss (Fig. 13) | Not replicated (3rd of 8) |
| Greedy mode: MR-VFL schedules the most vehicles and ends rounds before T_syn (Fig. 9 d-f) | **Replicated** |
| Greedy mode: MR-VFL finishes selection fastest | Partly (yes at density 20; at density 10 it is 8 s behind FEDDATE-CS) |
| Constant mode: MR-VFL has the shortest rounds and always reaches N_r = 20 (Fig. 9 a-c) | Not replicated |
| Constant mode: MR-VFL schedules faster than FEDDATE-CS and AVFL+filter | Partly (yes at density 20; at density 10 it is 4 s slower than AVFL+filter) |
| Fig. 10: the Mamba encoder beats LSTM and Transformer | Not run in the final setting |

## Replicated

**Fig. 8: macro strategies (final accuracy at 200 rounds).**

| Strategy | Final accuracy |
|---|---|
| Sigmoid | **77.9%** |
| Linear | 76.9% |
| Constant | 76.8% |
| FedAvg | 74.9% |

- The order matches the paper's Fig. 8(a), and the accuracy level is close to it (about 80% there).
- The sigmoid schedule leads from round ~60 on, which is when it adds vehicles fastest.

![fig8](results/runs/iter04/fig8/fig8_accuracy.png)

**Fig. 12: MR-VFL against the synchronous methods.**

| Method | Final accuracy |
|---|---|
| MR-VFL | **79.5%** |
| FEDDATE-CS | 77.5% |
| FDL-FL | 75.5% |
| FedAvg | 74.9% |

MR-VFL also beats three of the asynchronous methods: FedAsync (79.1%), PORT (75.3%) and FedBuff (73.1%).

**Fig. 9 (greedy selection).** Successfully scheduled vehicles per round:

| Density | MR-VFL | AVFL+filter | FedAvg | FEDDATE-CS |
|---|---|---|---|---|
| 10 | **23.8** | 23.3 | 18.9 | 18.1 |
| 20 | **47.0** | 46.1 | 37.9 | 36.5 |

- MR-VFL ends its rounds at 997-998 s.
- The benchmarks always run to the T_syn limit of 1000 s.

## Not replicated, and the likely reasons

**1. Early convergence of the macro schedule (Figs. 8 and 11, rounds 1-20).**

| Strategy | Early accuracy |
|---|---|
| Sigmoid | 33.9% |
| Linear | 34.6% |
| Constant | 39.0% |
| FedAvg | **42.9%** |

- In our simulation, methods that start with 20 vehicles per round learn faster per round than schedules that start with K0 = 10.
- The paper argues the opposite (Theorem V.4). Its argument is about slow vehicles holding up the round, which is a wall-clock effect, while the figures are plotted per round.
- **Likely reasons:**
  - K0, Kmax, κ1 and κ2 are not given in the paper; ours are assumptions.
  - Our grid traffic gives a different number of available vehicles per round than SUMO does.
  - With Dirichlet α = 0.1, fewer clients per round means less label coverage per round.

**2. MR-VFL first among all benchmarks (Fig. 12).**
- FADAS ends at 80.8%, against MR-VFL's 79.5%.
- Mean accuracy by window, MR-VFL against FADAS:

  | Rounds | MR-VFL | FADAS |
  |---|---|---|
  | 1-50 | 48.4% | 52.5% |
  | 51-100 | 71.7% | 71.7% |
  | 101-150 | 76.0% | 76.0% |
  | 151-175 | 77.8% | 77.6% |
  | 176-200 | 78.7% | 79.2% |

  The two are tied for most of the run. FADAS's lead at the end is within seed noise (std about 2 points).
- **Likely reasons:**
  - FADAS, FEDDATE-CS and PORT are our own re-implementations, and FADAS's server step was tuned by us (learning rate 0.01, ε = 1e-3).
  - The MR-VFL scheduler is trained for 20 episodes of 10 rounds, one 200-round run. The paper trains with whole-run episodes and does not state how many.

**3. Lowest training loss (Fig. 13).**

| Method | Mean training loss over all rounds |
|---|---|
| FEDDATE-CS | **0.764** |
| FedAvg | 0.810 |
| MR-VFL | 0.817 |

- The differences are small, and MR-VFL's loss is among the lowest by the last rounds.
- **Likely reasons:** the same as item 2. Also, the macro schedule aggregates only 10 vehicles in the early rounds, which raises the average over all rounds.

**4. Constant-mode scheduling (Fig. 9 a-c).**
- MR-VFL averages 18.4 / 18.6 successful updates out of N_r = 20, at density 10 / 20.
- FEDDATE-CS selects 20% extra vehicles and reaches 20.0 at density 20. Its rounds are therefore much shorter: 516 s against MR-VFL's 839 s.
- **Likely reasons:**
  - The scheduler's limited training.
  - Without SUMO, our 120 m RSU covers only 2 roads, so sojourn times are short and similar from vehicle to vehicle.

**5. Fig. 10 (decision models).** The LSTM and Transformer schedulers were not re-trained at
200 rounds, so Fig. 10 is not part of this report.

## Deviations that matter most for the failed trends
See the README for the full list. The most relevant ones:
1. A Python Manhattan grid with IDM car following, instead of SUMO on the Victoria map.
2. Assumed values for parameters the paper leaves out: the macro constants, the AVFL α formula (ρ = 0.8, capped by Eq. 13), the reward weights and E.
3. Shorter scheduler training (episode = 10 rounds, 20 episodes).
4. Additions to the scheduler that the paper does not describe:
   - a learned failure penalty;
   - an actor output regulariser;
   - an early selection close in greedy mode.
5. FEDDATE-CS, FADAS and PORT re-implemented from their papers.
