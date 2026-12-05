# Reused components and AI assistance

Everything we did not write ourselves is listed here, with a link and what it was used for.

| What | Where it is used | Source / note |
| --- | --- | --- |
| PyTorch `nn.GRU` | Only as a reference to verify our own GRU cell (`tests/test_gru.py`) | https://pytorch.org |
| scikit-learn | Logistic regression and decision tree (comparison models) | https://scikit-learn.org |
| scikit-learn `average_precision_score` | PR-AUC in `evaluation/evaluate.py`; threshold at 1% FPR, recall, FPR, attacks caught and money lost are our own code | https://scikit-learn.org |
| scikit-learn `StandardScaler`, `export_text` | Scaling for logistic regression; printing the top splits of the decision tree (`models/classic.py`). The choice of C, depth and imbalance strategy on val, the 1% FPR threshold and the app interface are our own code | https://scikit-learn.org |
| Claude (Anthropic), AI assistant | Wrote code for `evaluation/evaluate.py`, `models/classic.py` and their tests (`tests/test_evaluate.py`, `tests/test_classic.py`, `tests/fake_data.py`) from our team plan. Aleksandrina defined what to measure, checked it on Andrey's data, ran the experiments, chose the final models and can explain every part | https://claude.ai |
| PyYAML | Reading `configs/*.yaml` | https://pyyaml.org |
