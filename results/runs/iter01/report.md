# Iteration report: iter01

_commit: 2bf9795_

_reused: non-MR-VFL runs of fig8 fig9 copied from iter00_

Trend checklist: **6 / 18 passed**

| Fig. | Trend stated in the paper | Result | Numbers |
|---|---|---|---|
| 8 | Sigmoid macro has the highest early accuracy (rounds 1-20) | FAIL | AVFL (constant) 0.389, AVFL (linear) 0.341, AVFL (sigmoid) 0.368, FedAvg 0.409 |
| 8 | Sigmoid beats linear early (the paper's own example: Sec. VI-G, within 20 rounds) | PASS | sigmoid 0.368 vs linear 0.341 |
| 8 | Sigmoid macro has the highest final accuracy | PASS | AVFL (constant) 0.647, AVFL (linear) 0.665, AVFL (sigmoid) 0.674, FedAvg 0.658 |
| 11 | AVFL with macro scheduling beats AVFL without (early and final) | FAIL | macro early 0.368 / final 0.674 vs constant early 0.389 / final 0.647 |
| 9 | constant, density 10: MR-VFL has the shortest round time | FAIL | AVFL+filter 810.9, FedAvg 576.4, FEDDATE-CS 953.1, MR-VFL 802.6 |
| 9 | constant, density 10: MR-VFL schedules faster than FEDDATE-CS and AVFL+filter | PASS | AVFL+filter 755.1, FedAvg 567.2, FEDDATE-CS 863.9, MR-VFL 749.5 |
| 9 | constant, density 10: MR-VFL reliably reaches the 20 required updates (>= 95%) | FAIL | AVFL+filter 14.2, FedAvg 12.2, FEDDATE-CS 13.2, MR-VFL 14.4 |
| 9 | constant, density 20: MR-VFL has the shortest round time | FAIL | AVFL+filter 555.7, FedAvg 287.3, FEDDATE-CS 677.5, MR-VFL 554.5 |
| 9 | constant, density 20: MR-VFL schedules faster than FEDDATE-CS and AVFL+filter | PASS | AVFL+filter 530.9, FedAvg 277.6, FEDDATE-CS 635.9, MR-VFL 528.3 |
| 9 | constant, density 20: MR-VFL reliably reaches the 20 required updates (>= 95%) | FAIL | AVFL+filter 17.5, FedAvg 12.1, FEDDATE-CS 17.1, MR-VFL 17.6 |
| 9 | greedy, density 10: MR-VFL has the shortest round time | PASS | AVFL+filter 1000.0, FedAvg 1000.0, FEDDATE-CS 1000.0, MR-VFL 989.9 |
| 9 | greedy, density 10: MR-VFL completes selection fastest | FAIL | AVFL+filter 924.1, FedAvg 965.1, FEDDATE-CS 897.1, MR-VFL 910.9 |
| 9 | greedy, density 10: MR-VFL schedules the most vehicles successfully | FAIL | AVFL+filter 18.4, FedAvg 19.5, FEDDATE-CS 13.9, MR-VFL 18.3 |
| 9 | greedy, density 20: MR-VFL has the shortest round time | PASS | AVFL+filter 1000.0, FedAvg 1000.0, FEDDATE-CS 1000.0, MR-VFL 994.0 |
| 9 | greedy, density 20: MR-VFL completes selection fastest | FAIL | AVFL+filter 961.2, FedAvg 984.3, FEDDATE-CS 948.3, MR-VFL 954.3 |
| 9 | greedy, density 20: MR-VFL schedules the most vehicles successfully | FAIL | AVFL+filter 36.4, FedAvg 37.2, FEDDATE-CS 27.9, MR-VFL 37.1 |
| 12 | MR-VFL has the highest final accuracy of all benchmarks | FAIL | FedAsync 0.690, MR-VFL (sigmoid) 0.685, FedAvg 0.658, FADAS 0.657, FEDDATE-CS 0.644, PORT 0.639, FedBuff 0.625, FDL-FL 0.601 |
| 13 | MR-VFL converges fastest (lowest training loss averaged over all rounds) | FAIL | FedAvg 1.223, FedAsync 1.225, FEDDATE-CS 1.232, MR-VFL (sigmoid) 1.250, PORT 1.311, FedBuff 1.417, FADAS 1.453, FDL-FL 1.801 |

_final = last-5-round mean accuracy; early = mean over rounds 1-20; both averaged over seeds._

## Fig. 8: macro scheduling strategies

![fig8](fig8/fig8_accuracy.png)

| method | seeds | early | early_std | final | final_std |
|---|---|---|---|---|---|
| AVFL (constant) | 3 | 0.389 | 0.027 | 0.647 | 0.022 |
| AVFL (linear) | 3 | 0.341 | 0.025 | 0.665 | 0.005 |
| AVFL (sigmoid) | 3 | 0.368 | 0.044 | 0.674 | 0.006 |
| FedAvg | 3 | 0.409 | 0.039 | 0.658 | 0.016 |

## Fig. 11: effect of macro scheduling on AVFL

![fig11](fig11/fig11_accuracy.png)

## Fig. 9: scheduling efficiency

![fig9](fig9/fig9.png)

| mode | density | method | round_time | selection_time | n_success |
|---|---|---|---|---|---|
| constant | 10 | AVFL+filter | 810.9 | 755.1 | 14.2 |
| constant | 10 | FedAvg | 576.4 | 567.2 | 12.2 |
| constant | 10 | FEDDATE-CS | 953.1 | 863.9 | 13.2 |
| constant | 10 | MR-VFL | 802.6 | 749.5 | 14.4 |
| constant | 20 | AVFL+filter | 555.7 | 530.9 | 17.5 |
| constant | 20 | FedAvg | 287.3 | 277.6 | 12.1 |
| constant | 20 | FEDDATE-CS | 677.5 | 635.9 | 17.1 |
| constant | 20 | MR-VFL | 554.5 | 528.3 | 17.6 |
| greedy | 10 | AVFL+filter | 1000.0 | 924.1 | 18.4 |
| greedy | 10 | FedAvg | 1000.0 | 965.1 | 19.5 |
| greedy | 10 | FEDDATE-CS | 1000.0 | 897.1 | 13.9 |
| greedy | 10 | MR-VFL | 989.9 | 910.9 | 18.3 |
| greedy | 20 | AVFL+filter | 1000.0 | 961.2 | 36.4 |
| greedy | 20 | FedAvg | 1000.0 | 984.3 | 37.2 |
| greedy | 20 | FEDDATE-CS | 1000.0 | 948.3 | 27.9 |
| greedy | 20 | MR-VFL | 994.0 | 954.3 | 37.1 |

## Figs. 12 and 13: comparison with benchmarks

![fig12](fig12/fig12_accuracy.png)
![fig13](fig12/fig13_loss.png)

| method | seeds | early | final | final_std | loss_all_rounds | loss_final |
|---|---|---|---|---|---|---|
| FedAsync | 3 | 0.503 | 0.690 | 0.021 | 1.225 | 0.905 |
| MR-VFL (sigmoid) | 3 | 0.386 | 0.685 | 0.045 | 1.250 | 0.804 |
| FedAvg | 3 | 0.409 | 0.658 | 0.016 | 1.223 | 0.891 |
| FADAS | 3 | 0.383 | 0.657 | 0.007 | 1.453 | 1.060 |
| FEDDATE-CS | 3 | 0.416 | 0.644 | 0.050 | 1.232 | 0.930 |
| PORT | 3 | 0.353 | 0.639 | 0.011 | 1.311 | 0.926 |
| FedBuff | 3 | 0.325 | 0.625 | 0.014 | 1.417 | 0.984 |
| FDL-FL | 3 | 0.329 | 0.601 | 0.020 | 1.801 | 1.096 |

## Scheduler training: mamba_fmnist_training.csv

| episode | reward | success_rate | accuracy | dual_lambda | fail_lambda | actor_loss | critic_loss | term_time | term_acc | term_fair | term_acc_absmean | fail_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.0000 | 111.0247 | 0.9401 | 0.3441 | 0.0000 | 0.5050 | -1.6984 | 0.3090 | 0.8112 | 0.0119 | 0.0208 | 0.3031 | 0.0588 |
| 2.0000 | 163.0715 | 0.9736 | 0.5897 | 0.0000 | 0.4931 | -2.5960 | 0.2188 | 0.8373 | 0.0536 | 0.0329 | 0.3050 | 0.0253 |
| 3.0000 | 169.4329 | 0.9422 | 0.7076 | 0.0000 | 0.4971 | -3.1314 | 0.1778 | 0.7579 | 0.0571 | 0.0449 | 0.1521 | 0.0576 |
| 4.0000 | 173.4461 | 0.9418 | 0.7049 | 0.0000 | 0.5012 | -3.5324 | 0.1417 | 0.7106 | 0.0348 | 0.0423 | 0.1148 | 0.0584 |
| 5.0000 | 192.0602 | 0.9690 | 0.7592 | 0.0000 | 0.4917 | -3.8535 | 0.1531 | 0.7283 | 0.0106 | 0.0371 | 0.0979 | 0.0311 |
| 6.0000 | 110.0734 | 0.9541 | 0.3350 | 0.0000 | 0.4897 | -4.3129 | 0.1853 | 0.8293 | -0.0236 | 0.0284 | 0.3060 | 0.0458 |
| 7.0000 | 149.5877 | 0.9345 | 0.5921 | 0.0000 | 0.4974 | -4.7216 | 0.2078 | 0.7798 | 0.0924 | 0.0291 | 0.2349 | 0.0657 |
| 8.0000 | 165.7441 | 0.9920 | 0.6687 | 0.0000 | 0.4764 | -5.1459 | 0.1626 | 0.6761 | 0.0478 | 0.0322 | 0.1331 | 0.0082 |
| 9.0000 | 173.2542 | 0.9672 | 0.7108 | 0.0000 | 0.4678 | -5.4155 | 0.1947 | 0.6843 | 0.0182 | 0.0327 | 0.1427 | 0.0328 |
| 10.0000 | 171.1634 | 0.9621 | 0.7013 | 0.0000 | 0.4618 | -5.6427 | 0.2171 | 0.6463 | 0.0284 | 0.0407 | 0.1265 | 0.0381 |
| 11.0000 | 141.1873 | 0.9632 | 0.4438 | 0.0000 | 0.4552 | -5.9691 | 0.2392 | 0.8644 | 0.1431 | 0.0287 | 0.4291 | 0.0392 |
| 12.0000 | 151.3073 | 0.9689 | 0.6054 | 0.0000 | 0.4458 | -6.3098 | 0.2538 | 0.8086 | 0.0294 | 0.0357 | 0.2283 | 0.0303 |
| 13.0000 | 173.8840 | 0.9669 | 0.6330 | 0.0000 | 0.4373 | -6.5860 | 0.3095 | 0.7627 | 0.0265 | 0.0342 | 0.1669 | 0.0329 |
| 14.0000 | 186.2680 | 0.9778 | 0.7142 | 0.0000 | 0.4234 | -6.8206 | 0.2447 | 0.7323 | 0.0090 | 0.0365 | 0.0994 | 0.0219 |
| 15.0000 | 201.3163 | 0.9862 | 0.7314 | 0.0000 | 0.4053 | -7.0216 | 0.2973 | 0.7005 | 0.0512 | 0.0395 | 0.1048 | 0.0138 |

