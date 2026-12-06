# Iteration report: iter03

_commit: e9e43c9_

_reused: fig9 and fig12 (all methods incl. MR-VFL, 50 rounds) copied unchanged from iter02; only fig8/fig11 run at 200 rounds here_

Trend checklist: **9 / 18 passed**

| Fig. | Trend stated in the paper | Result | Numbers |
|---|---|---|---|
| 8 | Sigmoid macro has the highest early accuracy (rounds 1-20) | FAIL | AVFL (constant) 0.390, AVFL (linear) 0.346, AVFL (sigmoid) 0.339, FedAvg 0.429 |
| 8 | Sigmoid beats linear early (the paper's own example: Sec. VI-G, within 20 rounds) | FAIL | sigmoid 0.339 vs linear 0.346 |
| 8 | Sigmoid macro has the highest final accuracy | PASS | AVFL (constant) 0.768, AVFL (linear) 0.769, AVFL (sigmoid) 0.779, FedAvg 0.749 |
| 11 | AVFL with macro scheduling beats AVFL without (early and final) | FAIL | macro early 0.339 / final 0.779 vs constant early 0.390 / final 0.768 |
| 9 | constant, density 10: MR-VFL has the shortest round time | FAIL | AVFL+filter 957.5, FedAvg 1000.0, FEDDATE-CS 921.2, MR-VFL 952.8 |
| 9 | constant, density 10: MR-VFL schedules faster than FEDDATE-CS and AVFL+filter | FAIL | AVFL+filter 717.6, FedAvg 592.7, FEDDATE-CS 876.5, MR-VFL 723.4 |
| 9 | constant, density 10: MR-VFL reliably reaches the 20 required updates (>= 95%) | FAIL | AVFL+filter 17.8, FedAvg 12.1, FEDDATE-CS 17.5, MR-VFL 18.2 |
| 9 | constant, density 20: MR-VFL has the shortest round time | FAIL | AVFL+filter 846.5, FedAvg 1000.0, FEDDATE-CS 528.5, MR-VFL 888.1 |
| 9 | constant, density 20: MR-VFL schedules faster than FEDDATE-CS and AVFL+filter | PASS | AVFL+filter 375.6, FedAvg 282.0, FEDDATE-CS 522.7, MR-VFL 368.3 |
| 9 | constant, density 20: MR-VFL reliably reaches the 20 required updates (>= 95%) | FAIL | AVFL+filter 18.4, FedAvg 12.1, FEDDATE-CS 20.0, MR-VFL 18.5 |
| 9 | greedy, density 10: MR-VFL has the shortest round time | PASS | AVFL+filter 1000.0, FedAvg 1000.0, FEDDATE-CS 1000.0, MR-VFL 995.3 |
| 9 | greedy, density 10: MR-VFL completes selection fastest | PASS | AVFL+filter 958.5, FedAvg 965.1, FEDDATE-CS 948.6, MR-VFL 948.3 |
| 9 | greedy, density 10: MR-VFL schedules the most vehicles successfully | PASS | AVFL+filter 23.9, FedAvg 19.5, FEDDATE-CS 18.6, MR-VFL 24.0 |
| 9 | greedy, density 20: MR-VFL has the shortest round time | PASS | AVFL+filter 1000.0, FedAvg 1000.0, FEDDATE-CS 1000.0, MR-VFL 998.2 |
| 9 | greedy, density 20: MR-VFL completes selection fastest | PASS | AVFL+filter 980.6, FedAvg 984.3, FEDDATE-CS 974.5, MR-VFL 973.5 |
| 9 | greedy, density 20: MR-VFL schedules the most vehicles successfully | PASS | AVFL+filter 45.5, FedAvg 37.2, FEDDATE-CS 35.7, MR-VFL 46.4 |
| 12 | MR-VFL has the highest final accuracy of all benchmarks | PASS | MR-VFL (sigmoid) 0.699, FedAsync 0.690, FEDDATE-CS 0.686, FedAvg 0.658, FADAS 0.657, PORT 0.639, FedBuff 0.625, FDL-FL 0.589 |
| 13 | MR-VFL converges fastest (lowest training loss averaged over all rounds) | FAIL | FEDDATE-CS 1.148, MR-VFL (sigmoid) 1.182, FedAvg 1.208, FedAsync 1.225, PORT 1.311, FedBuff 1.417, FADAS 1.453, FDL-FL 1.962 |

_final = last-5-round mean accuracy; early = mean over rounds 1-20; both averaged over seeds._

## Fig. 8: macro scheduling strategies

![fig8](fig8/fig8_accuracy.png)

| method | seeds | early | early_std | final | final_std |
|---|---|---|---|---|---|
| AVFL (constant) | 3 | 0.390 | 0.004 | 0.768 | 0.018 |
| AVFL (linear) | 3 | 0.346 | 0.022 | 0.769 | 0.023 |
| AVFL (sigmoid) | 3 | 0.339 | 0.043 | 0.779 | 0.021 |
| FedAvg | 3 | 0.429 | 0.035 | 0.749 | 0.025 |

## Fig. 11: effect of macro scheduling on AVFL

![fig11](fig11/fig11_accuracy.png)

## Fig. 9: scheduling efficiency

![fig9](fig9/fig9.png)

| mode | density | method | round_time | selection_time | n_success |
|---|---|---|---|---|---|
| constant | 10 | AVFL+filter | 957.5 | 717.6 | 17.8 |
| constant | 10 | FedAvg | 1000.0 | 592.7 | 12.1 |
| constant | 10 | FEDDATE-CS | 921.2 | 876.5 | 17.5 |
| constant | 10 | MR-VFL | 952.8 | 723.4 | 18.2 |
| constant | 20 | AVFL+filter | 846.5 | 375.6 | 18.4 |
| constant | 20 | FedAvg | 1000.0 | 282.0 | 12.1 |
| constant | 20 | FEDDATE-CS | 528.5 | 522.7 | 20.0 |
| constant | 20 | MR-VFL | 888.1 | 368.3 | 18.5 |
| greedy | 10 | AVFL+filter | 1000.0 | 958.5 | 23.9 |
| greedy | 10 | FedAvg | 1000.0 | 965.1 | 19.5 |
| greedy | 10 | FEDDATE-CS | 1000.0 | 948.6 | 18.6 |
| greedy | 10 | MR-VFL | 995.3 | 948.3 | 24.0 |
| greedy | 20 | AVFL+filter | 1000.0 | 980.6 | 45.5 |
| greedy | 20 | FedAvg | 1000.0 | 984.3 | 37.2 |
| greedy | 20 | FEDDATE-CS | 1000.0 | 974.5 | 35.7 |
| greedy | 20 | MR-VFL | 998.2 | 973.5 | 46.4 |

## Figs. 12 and 13: comparison with benchmarks

![fig12](fig12/fig12_accuracy.png)
![fig13](fig12/fig13_loss.png)

| method | seeds | early | final | final_std | loss_all_rounds | loss_final |
|---|---|---|---|---|---|---|
| MR-VFL (sigmoid) | 3 | 0.402 | 0.699 | 0.020 | 1.182 | 0.755 |
| FedAsync | 3 | 0.503 | 0.690 | 0.021 | 1.225 | 0.905 |
| FEDDATE-CS | 3 | 0.451 | 0.686 | 0.012 | 1.148 | 0.808 |
| FedAvg | 3 | 0.429 | 0.658 | 0.031 | 1.208 | 0.882 |
| FADAS | 3 | 0.383 | 0.657 | 0.007 | 1.453 | 1.060 |
| PORT | 3 | 0.353 | 0.639 | 0.011 | 1.311 | 0.926 |
| FedBuff | 3 | 0.325 | 0.625 | 0.014 | 1.417 | 0.984 |
| FDL-FL | 3 | 0.320 | 0.589 | 0.056 | 1.962 | 1.272 |

