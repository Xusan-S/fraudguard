# FraudGuard

Real-time fraud detection for a mini banking app. Team project, Artificial Intelligence (SOC4040), Inha University in Tashkent, Fall 2026.

Team: Xusan Samatov, Andrey Sedelkov, Amir Shayxutdinov, Aleksandrina Ryazanova.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
```

## Structure

| Folder | What | Owner |
| --- | --- | --- |
| `simulator/` | Synthetic users, transactions and fraud scenarios | Andrey |
| `features/` | Features and explanations (`explain()`) | Andrey |
| `models/` | Rules, logistic regression, decision tree, MLP (NumPy), GRU | All |
| `evaluation/` | `evaluate.py`, comparison tables | Aleksandrina |
| `app/` | Mini bank web app (FastAPI) | Amir |
| `artifacts/` | Saved trained models loaded by the app | All |
| `experiments/log.csv` | One row per experiment run | All |
| `docs/` | Project plans | Xusan |

## Data

```bash
python -m simulator.generate          # writes data/v2/transactions.parquet and splits.json
python -m features.build              # writes data/v2/features.parquet
```

Data is not committed: everyone generates the same data with this command. Columns and options: `simulator/README.md`.
