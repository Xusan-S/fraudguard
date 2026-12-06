# Reused components and AI assistance

Everything we did not write ourselves is listed here, with a link and what it was used for.

| What | Where it is used | Source / note |
| --- | --- | --- |
| PyTorch `nn.GRU` | Only as a reference to verify our own GRU cell (`tests/test_gru.py`) | https://pytorch.org |
| scikit-learn | Logistic regression and decision tree (comparison models) | https://scikit-learn.org |
| scikit-learn `average_precision_score` | PR-AUC for early stopping of the MLP (`models/mlp_numpy.py`) and in `evaluation/evaluate.py`; threshold at 1% FPR, recall, FPR, attacks caught and money lost are our own code | https://scikit-learn.org |
| scikit-learn `StandardScaler`, `export_text` | Scaling for logistic regression; printing the top splits of the decision tree (`models/classic.py`). The choice of C, depth and imbalance strategy on val, the 1% FPR threshold and the app interface are our own code | https://scikit-learn.org |
| matplotlib | Charts for slide 6 (`evaluation/report.py`); colors from a validated colorblind-safe palette | https://matplotlib.org |
| Claude (Anthropic), AI assistant | Wrote code for `evaluation/evaluate.py`, `models/classic.py`, `evaluation/e2_anomalies.py`, `evaluation/report.py`, the app QA script `tests/qa_app.py` and their tests (`tests/test_evaluate.py`, `tests/test_classic.py`, `tests/test_e2.py`, `tests/test_report.py`, `tests/fake_data.py`) from our team plan. Aleksandrina defined what to measure, checked it on Andrey's data, ran the experiments, chose the final models and can explain every part | https://claude.ai |
| PyYAML | Reading `configs/*.yaml` | https://pyyaml.org |
| FastAPI, Uvicorn, Pydantic | Web server and input checks of the mini bank app (`app/`) | https://fastapi.tiangolo.com |
| Claude (Anthropic), AI assistant | Helped write the app (`app/`, `tests/test_app.py`) and the NumPy MLP (`models/mlp_numpy.py`, `tests/test_mlp.py`); code reviewed and explained by Amir | https://claude.ai |
