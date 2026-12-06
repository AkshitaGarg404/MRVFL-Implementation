# Iteration report: iter04

_commit: fa41847_

_reused: fig8 (all runs, 200 rounds) copied unchanged from iter03_

Trend checklist: **7 / 18 passed**

| Fig. | Trend stated in the paper | Result | Numbers |
|---|---|---|---|
| 8 | Sigmoid macro has the highest early accuracy (rounds 1-20) | FAIL | AVFL (constant) 0.390, AVFL (linear) 0.346, AVFL (sigmoid) 0.339, FedAvg 0.429 |
| 8 | Sigmoid beats linear early (the paper's own example: Sec. VI-G, within 20 rounds) | FAIL | sigmoid 0.339 vs linear 0.346 |
| 8 | Sigmoid macro has the highest final accuracy | PASS | AVFL (constant) 0.768, AVFL (linear) 0.769, AVFL (sigmoid) 0.779, FedAvg 0.749 |
| 11 | AVFL with macro scheduling beats AVFL without (early and final) | FAIL | macro early 0.339 / final 0.779 vs constant early 0.390 / final 0.768 |
| 9 | constant, density 10: MR-VFL has the shortest round time | FAIL | AVFL+filter 968.9, FedAvg 1000.0, FEDDATE-CS 934.4, MR-VFL 941.9 |
| 9 | constant, density 10: MR-VFL schedules faster than FEDDATE-CS and AVFL+filter | FAIL | AVFL+filter 737.8, FedAvg 602.8, FEDDATE-CS 894.0, MR-VFL 741.5 |
| 9 | constant, density 10: MR-VFL reliably reaches the 20 required updates (>= 95%) | FAIL | AVFL+filter 17.8, FedAvg 12.1, FEDDATE-CS 17.3, MR-VFL 18.4 |
| 9 | constant, density 20: MR-VFL has the shortest round time | FAIL | AVFL+filter 904.4, FedAvg 1000.0, FEDDATE-CS 515.5, MR-VFL 839.1 |
| 9 | constant, density 20: MR-VFL schedules faster than FEDDATE-CS and AVFL+filter | PASS | AVFL+filter 360.4, FedAvg 280.6, FEDDATE-CS 510.1, MR-VFL 359.1 |
| 9 | constant, density 20: MR-VFL reliably reaches the 20 required updates (>= 95%) | FAIL | AVFL+filter 18.2, FedAvg 12.2, FEDDATE-CS 20.0, MR-VFL 18.6 |
| 9 | greedy, density 10: MR-VFL has the shortest round time | PASS | AVFL+filter 1000.0, FedAvg 1000.0, FEDDATE-CS 1000.0, MR-VFL 997.1 |
| 9 | greedy, density 10: MR-VFL completes selection fastest | FAIL | AVFL+filter 955.0, FedAvg 964.6, FEDDATE-CS 943.7, MR-VFL 952.0 |
| 9 | greedy, density 10: MR-VFL schedules the most vehicles successfully | PASS | AVFL+filter 23.3, FedAvg 18.9, FEDDATE-CS 18.1, MR-VFL 23.8 |
| 9 | greedy, density 20: MR-VFL has the shortest round time | PASS | AVFL+filter 1000.0, FedAvg 1000.0, FEDDATE-CS 1000.0, MR-VFL 997.9 |
| 9 | greedy, density 20: MR-VFL completes selection fastest | PASS | AVFL+filter 978.9, FedAvg 983.0, FEDDATE-CS 973.3, MR-VFL 972.8 |
| 9 | greedy, density 20: MR-VFL schedules the most vehicles successfully | PASS | AVFL+filter 46.1, FedAvg 37.9, FEDDATE-CS 36.5, MR-VFL 47.0 |
| 12 | MR-VFL has the highest final accuracy of all benchmarks | FAIL | FADAS 0.808, MR-VFL (sigmoid) 0.795, FedAsync 0.791, FEDDATE-CS 0.775, FDL-FL 0.755, PORT 0.753, FedAvg 0.749, FedBuff 0.731 |
| 13 | MR-VFL converges fastest (lowest training loss averaged over all rounds) | FAIL | FEDDATE-CS 0.764, FedAvg 0.810, MR-VFL (sigmoid) 0.817, FedAsync 0.858, FADAS 0.869, PORT 0.889, FedBuff 0.959, FDL-FL 1.137 |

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
| constant | 10 | AVFL+filter | 968.9 | 737.8 | 17.8 |
| constant | 10 | FedAvg | 1000.0 | 602.8 | 12.1 |
| constant | 10 | FEDDATE-CS | 934.4 | 894.0 | 17.3 |
| constant | 10 | MR-VFL | 941.9 | 741.5 | 18.4 |
| constant | 20 | AVFL+filter | 904.4 | 360.4 | 18.2 |
| constant | 20 | FedAvg | 1000.0 | 280.6 | 12.2 |
| constant | 20 | FEDDATE-CS | 515.5 | 510.1 | 20.0 |
| constant | 20 | MR-VFL | 839.1 | 359.1 | 18.6 |
| greedy | 10 | AVFL+filter | 1000.0 | 955.0 | 23.3 |
| greedy | 10 | FedAvg | 1000.0 | 964.6 | 18.9 |
| greedy | 10 | FEDDATE-CS | 1000.0 | 943.7 | 18.1 |
| greedy | 10 | MR-VFL | 997.1 | 952.0 | 23.8 |
| greedy | 20 | AVFL+filter | 1000.0 | 978.9 | 46.1 |
| greedy | 20 | FedAvg | 1000.0 | 983.0 | 37.9 |
| greedy | 20 | FEDDATE-CS | 1000.0 | 973.3 | 36.5 |
| greedy | 20 | MR-VFL | 997.9 | 972.8 | 47.0 |

## Figs. 12 and 13: comparison with benchmarks

![fig12](fig12/fig12_accuracy.png)
![fig13](fig12/fig13_loss.png)

| method | seeds | early | final | final_std | loss_all_rounds | loss_final |
|---|---|---|---|---|---|---|
| FADAS | 3 | 0.383 | 0.808 | 0.018 | 0.869 | 0.525 |
| MR-VFL (sigmoid) | 3 | 0.343 | 0.795 | 0.005 | 0.817 | 0.509 |
| FedAsync | 3 | 0.503 | 0.791 | 0.014 | 0.858 | 0.619 |
| FEDDATE-CS | 3 | 0.451 | 0.775 | 0.007 | 0.764 | 0.559 |
| FDL-FL | 3 | 0.320 | 0.755 | 0.025 | 1.137 | 0.734 |
| PORT | 3 | 0.353 | 0.753 | 0.020 | 0.889 | 0.622 |
| FedAvg | 3 | 0.429 | 0.749 | 0.025 | 0.810 | 0.605 |
| FedBuff | 3 | 0.325 | 0.731 | 0.013 | 0.959 | 0.685 |

## Scheduler training: mamba_fmnist_training.csv

| episode | reward | success_rate | accuracy | dual_lambda | fail_lambda | actor_loss | critic_loss | term_time | term_acc | term_fair | term_acc_absmean | fail_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.0000 | 97.8181 | 0.9600 | 0.4879 | 0.0000 | 0.4950 | -2.2564 | 0.4125 | 0.8469 | 0.2148 | 0.0220 | 0.5431 | 0.0400 |
| 2.0000 | 97.2890 | 0.9400 | 0.5846 | 0.0000 | 0.5000 | -3.0891 | 0.2397 | 0.9279 | 0.1630 | 0.0245 | 0.4404 | 0.0600 |
| 3.0000 | 102.3261 | 0.8945 | 0.6409 | 0.0000 | 0.5277 | -3.9276 | 0.2248 | 0.9123 | 0.2499 | 0.0258 | 0.3615 | 0.1038 |
| 4.0000 | 94.4262 | 0.9220 | 0.7134 | 0.0000 | 0.5417 | -4.5926 | 0.2365 | 0.9213 | 0.0423 | 0.0275 | 0.2181 | 0.0783 |
| 5.0000 | 118.0129 | 0.9531 | 0.6628 | 0.0000 | 0.5402 | -5.2395 | 0.2533 | 0.8796 | 0.0805 | 0.0270 | 0.2106 | 0.0441 |
| 6.0000 | 141.9828 | 0.9585 | 0.7167 | 0.0000 | 0.5360 | -5.7678 | 0.2119 | 0.8422 | 0.0517 | 0.0263 | 0.1548 | 0.0400 |
| 7.0000 | 164.2044 | 0.9539 | 0.7084 | 0.0000 | 0.5340 | -6.2613 | 0.2875 | 0.7906 | 0.0459 | 0.0292 | 0.1312 | 0.0455 |
| 8.0000 | 175.6045 | 0.9474 | 0.6598 | 0.0000 | 0.5353 | -6.6719 | 0.2475 | 0.7486 | 0.0253 | 0.0329 | 0.1047 | 0.0536 |
| 9.0000 | 180.7772 | 0.9643 | 0.7540 | 0.0000 | 0.5282 | -6.9522 | 0.1607 | 0.6933 | 0.0193 | 0.0333 | 0.0814 | 0.0352 |
| 10.0000 | 186.8852 | 0.9491 | 0.7710 | 0.0000 | 0.5286 | -7.1711 | 0.1709 | 0.7284 | 0.0139 | 0.0417 | 0.0737 | 0.0512 |
| 11.0000 | 189.0023 | 0.9567 | 0.7709 | 0.0000 | 0.5253 | -7.3808 | 0.2385 | 0.7100 | 0.0137 | 0.0415 | 0.0685 | 0.0433 |
| 12.0000 | 181.6742 | 0.9367 | 0.7746 | 0.0000 | 0.5319 | -7.5277 | 0.2502 | 0.7024 | 0.0127 | 0.0329 | 0.0633 | 0.0633 |
| 13.0000 | 193.8991 | 0.9667 | 0.7770 | 0.0000 | 0.5236 | -7.6646 | 0.2218 | 0.7061 | 0.0179 | 0.0372 | 0.0831 | 0.0333 |
| 14.0000 | 178.2266 | 0.9433 | 0.7529 | 0.0000 | 0.5269 | -7.7864 | 0.2906 | 0.6739 | 0.0232 | 0.0356 | 0.0745 | 0.0567 |
| 15.0000 | 202.3968 | 0.9567 | 0.7886 | 0.0000 | 0.5236 | -7.8635 | 0.3015 | 0.7299 | 0.0336 | 0.0346 | 0.0846 | 0.0433 |
| 16.0000 | 183.4989 | 0.9400 | 0.7676 | 0.0000 | 0.5286 | -7.9473 | 0.4385 | 0.7280 | 0.0001 | 0.0439 | 0.0830 | 0.0600 |
| 17.0000 | 192.6813 | 0.9300 | 0.7821 | 0.0000 | 0.5386 | -8.0293 | 0.3366 | 0.7216 | 0.0487 | 0.0397 | 0.0875 | 0.0700 |
| 18.0000 | 188.3985 | 0.9667 | 0.8062 | 0.0000 | 0.5303 | -8.0790 | 0.4132 | 0.7170 | -0.0008 | 0.0481 | 0.0814 | 0.0333 |
| 19.0000 | 175.0270 | 0.9333 | 0.8147 | 0.0000 | 0.5386 | -8.1525 | 0.3347 | 0.6883 | 0.0154 | 0.0406 | 0.0731 | 0.0667 |
| 20.0000 | 169.9760 | 0.9300 | 0.8051 | 0.0000 | 0.5486 | -8.2131 | 0.3331 | 0.6793 | 0.0099 | 0.0392 | 0.0677 | 0.0700 |

