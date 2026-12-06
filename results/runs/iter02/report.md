# Iteration report: iter02

_commit: f8da436_

Trend checklist: **9 / 18 passed**

| Fig. | Trend stated in the paper | Result | Numbers |
|---|---|---|---|
| 8 | Sigmoid macro has the highest early accuracy (rounds 1-20) | FAIL | AVFL (constant) 0.394, AVFL (linear) 0.376, AVFL (sigmoid) 0.381, FedAvg 0.429 |
| 8 | Sigmoid beats linear early (the paper's own example: Sec. VI-G, within 20 rounds) | PASS | sigmoid 0.381 vs linear 0.376 |
| 8 | Sigmoid macro has the highest final accuracy | FAIL | AVFL (constant) 0.661, AVFL (linear) 0.693, AVFL (sigmoid) 0.666, FedAvg 0.658 |
| 11 | AVFL with macro scheduling beats AVFL without (early and final) | FAIL | macro early 0.381 / final 0.666 vs constant early 0.394 / final 0.661 |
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
| AVFL (constant) | 3 | 0.394 | 0.001 | 0.661 | 0.014 |
| AVFL (linear) | 3 | 0.376 | 0.020 | 0.693 | 0.014 |
| AVFL (sigmoid) | 3 | 0.381 | 0.014 | 0.666 | 0.027 |
| FedAvg | 3 | 0.429 | 0.035 | 0.658 | 0.031 |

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

## Scheduler training: mamba_fmnist_training.csv

| episode | reward | success_rate | accuracy | dual_lambda | fail_lambda | actor_loss | critic_loss | term_time | term_acc | term_fair | term_acc_absmean | fail_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.0000 | 114.2741 | 0.9556 | 0.4561 | 0.0000 | 0.4972 | -1.5886 | 0.4304 | 0.7935 | 0.0364 | 0.0236 | 0.3219 | 0.0458 |
| 2.0000 | 164.5898 | 0.9655 | 0.5984 | 0.0000 | 0.4895 | -2.6376 | 0.2653 | 0.8003 | 0.1097 | 0.0303 | 0.2285 | 0.0354 |
| 3.0000 | 168.8187 | 0.9260 | 0.6947 | 0.0000 | 0.5015 | -3.1528 | 0.2652 | 0.7898 | 0.0277 | 0.0277 | 0.1433 | 0.0741 |
| 4.0000 | 166.2779 | 0.9276 | 0.7296 | 0.0000 | 0.5126 | -3.7027 | 0.1957 | 0.6923 | 0.0363 | 0.0343 | 0.1204 | 0.0730 |
| 5.0000 | 169.5289 | 0.9169 | 0.7149 | 0.0000 | 0.5292 | -4.0305 | 0.1876 | 0.6944 | 0.0242 | 0.0319 | 0.1051 | 0.0830 |
| 6.0000 | 102.9740 | 0.9347 | 0.3933 | 0.0000 | 0.5369 | -4.4218 | 0.2573 | 0.8360 | -0.0573 | 0.0214 | 0.3709 | 0.0654 |
| 7.0000 | 151.6876 | 0.9591 | 0.6785 | 0.0000 | 0.5323 | -4.7653 | 0.2646 | 0.8069 | 0.0414 | 0.0274 | 0.2321 | 0.0404 |
| 8.0000 | 162.3294 | 0.9459 | 0.7048 | 0.0000 | 0.5344 | -5.1252 | 0.2578 | 0.7314 | 0.0378 | 0.0333 | 0.2102 | 0.0535 |
| 9.0000 | 156.0058 | 0.9488 | 0.6933 | 0.0000 | 0.5350 | -5.4885 | 0.2473 | 0.6672 | -0.0058 | 0.0325 | 0.1695 | 0.0511 |
| 10.0000 | 169.9151 | 0.9585 | 0.7180 | 0.0000 | 0.5307 | -5.6612 | 0.2732 | 0.6703 | 0.0025 | 0.0363 | 0.1094 | 0.0415 |
| 11.0000 | 149.6450 | 0.9732 | 0.5311 | 0.0000 | 0.5191 | -5.9377 | 0.2733 | 0.8560 | 0.1903 | 0.0279 | 0.3077 | 0.0261 |
| 12.0000 | 145.8459 | 0.9552 | 0.6501 | 0.0000 | 0.5165 | -6.2660 | 0.3059 | 0.7830 | 0.0424 | 0.0293 | 0.2242 | 0.0455 |
| 13.0000 | 160.8383 | 0.9381 | 0.6850 | 0.0000 | 0.5225 | -6.6269 | 0.2875 | 0.7297 | 0.0386 | 0.0287 | 0.1574 | 0.0617 |
| 14.0000 | 171.7318 | 0.9631 | 0.7332 | 0.0000 | 0.5159 | -6.8635 | 0.2956 | 0.6761 | 0.0299 | 0.0357 | 0.1146 | 0.0365 |
| 15.0000 | 173.8796 | 0.9793 | 0.7373 | 0.0000 | 0.5013 | -7.0332 | 0.2801 | 0.6367 | 0.0252 | 0.0366 | 0.1142 | 0.0208 |

