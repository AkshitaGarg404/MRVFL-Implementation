# Iteration report: iter00

_commit: 82521cb_

_reused: iter00 Mamba training stopped after 1-2 episodes (user decision: scheduler known broken; iter00 = baselines only)_

Trend checklist: **2 / 4 passed**

| Fig. | Trend stated in the paper | Result | Numbers |
|---|---|---|---|
| 8 | Sigmoid macro has the highest early accuracy (rounds 1-20) | FAIL | AVFL (constant) 0.389, AVFL (linear) 0.341, AVFL (sigmoid) 0.368, FedAvg 0.409 |
| 8 | Sigmoid beats linear early (the paper's own example: Sec. VI-G, within 20 rounds) | PASS | sigmoid 0.368 vs linear 0.341 |
| 8 | Sigmoid macro has the highest final accuracy | PASS | AVFL (constant) 0.647, AVFL (linear) 0.665, AVFL (sigmoid) 0.674, FedAvg 0.658 |
| 11 | AVFL with macro scheduling beats AVFL without (early and final) | FAIL | macro early 0.368 / final 0.674 vs constant early 0.389 / final 0.647 |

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
| constant | 20 | AVFL+filter | 555.7 | 530.9 | 17.5 |
| constant | 20 | FedAvg | 287.3 | 277.6 | 12.1 |
| constant | 20 | FEDDATE-CS | 677.5 | 635.9 | 17.1 |
| greedy | 10 | AVFL+filter | 1000.0 | 924.1 | 18.4 |
| greedy | 10 | FedAvg | 1000.0 | 965.1 | 19.5 |
| greedy | 10 | FEDDATE-CS | 1000.0 | 897.1 | 13.9 |
| greedy | 20 | AVFL+filter | 1000.0 | 961.2 | 36.4 |
| greedy | 20 | FedAvg | 1000.0 | 984.3 | 37.2 |
| greedy | 20 | FEDDATE-CS | 1000.0 | 948.3 | 27.9 |

## Figs. 12 and 13: comparison with benchmarks

![fig12](fig12/fig12_accuracy.png)
![fig13](fig12/fig13_loss.png)

| method | seeds | early | final | final_std | loss_all_rounds | loss_final |
|---|---|---|---|---|---|---|
| FedAsync | 3 | 0.503 | 0.690 | 0.021 | 1.250 | 0.927 |
| FedAvg | 3 | 0.409 | 0.658 | 0.016 | 1.237 | 0.920 |
| FEDDATE-CS | 3 | 0.416 | 0.644 | 0.050 | 1.241 | 0.948 |
| PORT | 3 | 0.353 | 0.639 | 0.011 | 1.323 | 0.942 |
| FedBuff | 3 | 0.325 | 0.621 | 0.019 | 1.426 | 1.004 |
| FDL-FL | 3 | 0.329 | 0.601 | 0.020 | 1.817 | 1.118 |
| FADAS | 3 | 0.109 | 0.100 | 0.000 | 6.552 | 2.323 |

