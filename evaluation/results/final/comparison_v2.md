| Model | Val PR-AUC (selection) | PR-AUC known schemes | PR-AUC new schemes | Recall @1% FPR known | Recall @1% FPR new | Honest unusual ops blocked | Selected |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline: always honest (accuracy 99.1%) | 0.006 | 0.009 | 0.009 | 0.0% | 0.0% | 0.0% |  |
| Rules | 0.533 | 0.645 | 0.051 | 70.4% | 11.9% | 6.1% |  |
| Logistic regression | 0.867 | 0.927 | 0.045 | 95.1% | 5.8% | 3.6% |  |
| Decision tree | 0.805 | 0.864 | 0.038 | 95.1% | 10.2% | 3.1% |  |
| MLP | 0.967 | 0.979 | 0.104 | 99.7% | 18.4% | 3.4% |  |
| GRU | 0.975 | 0.980 | 0.123 | 99.7% | 20.3% | 6.1% | ✓ |

Selection uses val only. Recall is measured with 1% of honest operations blocked on val.
Decision tree: few distinct scores, many operations exactly at the threshold. The table blocks a share of them to reach exactly 1%; the app blocks only scores above the threshold, so in the app it blocks 0.1% of honest operations and catches 94.3% (known) / 5.4% (new).
