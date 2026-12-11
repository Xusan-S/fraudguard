# FraudGuard

Real-time fraud detection for a mini banking app. Team project, Artificial Intelligence (SOC4040), Inha University in Tashkent, Fall 2026.

Team: Xusan Samatov, Andrey Sedelkov, Amir Shayxutdinov, Aleksandrina Ryazanova.

## Quick start (one command)

An alternative to the manual steps below: it creates `.venv`, installs `requirements.txt`, generates `data/v2`
and starts the app at http://127.0.0.1:8000. Each step runs only when needed, so the second start takes seconds.

```bash
./start.sh            # macOS / Linux     (Windows: start.bat)
./start.sh --demo     # + the step-by-step demo presentation (installs Playwright and Chromium once)
```

It needs Python 3.11–3.13 and finds it itself; if there is none, it installs 3.11 with Homebrew (macOS) or winget (Windows).
Options: `--port N`, `--no-browser`, `--reinstall` (a clean `.venv`). Details: `start.py`.

## Setup

Requires Python 3.11 or newer. Versions in `requirements.txt` are pinned: the saved models need exactly these versions.

```bash
python3.11 -m venv .venv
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

## Mini bank app

```bash
python -m simulator.generate          # demo clients come from data/v2 (honest test_seen users)
python -m features.build              # data/v2/features.parquet, needed by models.rules
python -m models.rules --version v2   # artifacts/rules.json, until the trained models are in artifacts/
uvicorn app.main:app                  # then open http://127.0.0.1:8000
```

The app loads every model it finds in `artifacts/` (contract 5: `load(path)` and `.score(history, txn)`)
and never trains anything. Models with no file are shown as unavailable. Pick the start model with
`FRAUDGUARD_MODEL=gru uvicorn app.main:app`.

| File | Model |
| --- | --- |
| `artifacts/rules.json` | Rules (`models.rules`) |
| `artifacts/logreg.pkl`, `artifacts/tree.pkl` | Logistic regression, decision tree (`models.classic`) |
| `artifacts/mlp.npz` | MLP (`models.mlp_numpy`) |
| `artifacts/gru.pt` | GRU (`models.gru_scorer`) |

API: `POST /api/transactions` (new operation -> decision, fraud probability, up to 3 reasons),
`GET /api/users/{id}` (balance and history), `POST /api/users/{id}/clock` (demo time),
`POST /api/users/{id}/income` (top-up, salary, micro-loan: not scored, kept in the history),
`POST /api/users/{id}/confirm` (the client confirms a blocked operation was them),
`POST /api/demo/reset`, `GET /api/demo/scenarios`, `POST /api/demo/replay/{scenario}?victim=0`
(play a fraud scenario from the test data step by step through the selected model: the victim's real
history up to the attack, then every operation of the attack; the first block stops it; see `app/replay.py`),
`GET /api/models`, `POST /api/model` (choose the model).
Wrong input gets a 400/404 with a clear message and does not stop the server.

After a block the client's outgoing operations are frozen (423) until the client confirms. Blocked attempts
are not in the history, so without the freeze a fraudster could retry later and pass once the 1-hour windows
empty. State is kept in memory: a restart (or Reset demo) brings the demo back to its start.

## Demo presentation (step by step, on click)

```bash
pip install -r requirements-demo.txt && python -m playwright install chromium   # once, only for the person who runs the demo
python -m simulator.generate                                      # data/v2, if not there yet
python -m tests.demo_presentation                                 # starts the app if it is not running
```

A browser opens the real app (the same server and trained models as above) and plays the demo scenarios.
Before every action the field it touches is highlighted and the rest of the page is darkened; nothing happens
until you click **Next** (or press Space, Right arrow or PageDown, so a presenter remote works). The list on the
left shows all scenarios: click one to jump to it (the demo is reset first). Every result is checked like an
autotest: PASS / FAIL next to the scenario and in the terminal. The app's code is not changed: the panels are
added by the browser only during the demo.

Scenarios: a normal payment; stolen account and "It was NOT me"; loan taken in the client's name; card testing;
an honest big transfer blocked by GRU and made after "It was me" (logistic regression approves it); a scheme never
seen in training (social engineering, "Play an attack": logistic regression misses, GRU catches); rules and
impossible travel; the 1-sum "check" transfer (a limitation); the demo pensioner.

Options: `--auto` (no clicks: a quick check before a rehearsal, all checks should pass), `--start N`
(start from scenario N), `--headless`, `--url`.

## GRU (final model)

```bash
python -m models.train_gru --overfit                       # sanity check: loss on a fake batch goes to ~0
python -m models.train_gru --version v2 --seed 0           # -> artifacts/gru.pt, predictions/gru_v2_*.csv
python -m models.train_gru --version v2 --seed 1           # -> artifacts/gru_s1.pt, predictions/gru_s1_v2_*.csv
python -m models.train_gru --version v2 --seed 2           # -> artifacts/gru_s2.pt, predictions/gru_s2_v2_*.csv
python -m models.train_gru --version v2 --features raw     # experiment E7: raw features only
python -m models.train_gru --version v2 --shuffle-labels   # leakage check: PR-AUC must fall to the fraud rate
python -m evaluation.select_on_val --version v2 --models rules logreg tree mlp gru gru_s1 gru_s2   # selection on val only
```

The final model is GRU seed 2 (best val PR-AUC, 0.9751; the rule was fixed before looking at test).
The committed `artifacts/gru.pt` is a copy of `gru_s2.pt`. Retraining with `--seed 0` overwrites
`artifacts/gru.pt`, so to reproduce the final model run seed 2 and copy `gru_s2.pt` to `gru.pt`.

App QA before every rehearsal: `python -m tests.qa_app` checks the checklist through the API for every model
(bad input, freeze, reset, attack replays, 20 operations in a row); manual steps and results are in
`evaluation/APP_QA_CHECKLIST.md`.

## Models and evaluation (logistic regression, decision tree, comparison tables)

```bash
python -m models.classic --version v2      # logreg + tree, experiments E3 and E4, best setting chosen on val
                                           # -> artifacts/logreg.pkl, artifacts/tree.pkl, predictions/, rows in experiments/log.csv
python -m evaluation.evaluate --version v2 --models rules logreg tree mlp gru_s2
                                           # -> evaluation/results/main_v2.csv, by_scenario_v2.csv, false_blocks_by_anomaly_v2.csv
python -m evaluation.report --version v2 --models rules logreg tree mlp gru_s2:GRU
                                           # slide 6: comparison table (val PR-AUC used for selection + test metrics,
                                           # "always honest" baseline) and 3 charts -> evaluation/results/final/
```

Every model saves `predictions/<model>_<version>_<split>.csv` (columns `txn_id, score`) for `val`, `test_seen`
and `test_unseen` (contract 4); income operations are not scored. `evaluate.py` reads only these files, so every
model is compared on the same operations with the same metrics: PR-AUC, recall at 1% FPR, attacks caught, money
lost before the first block, recall by fraud scenario, false blocks on honest unusual operations by type.

The threshold is chosen on `val` so that 1% of honest operations are blocked. Operations exactly at the threshold
(many for the tree, which has ~20 distinct scores) are counted as blocked with the share that gives exactly 1%;
the `*_strict` columns show the app's rule (block only `score > threshold`). Run all models in one command:
each run rewrites `evaluation/results/main_<version>.csv`.

Experiment E2 (are honest anomalies needed in the training data?):

```bash
python -m simulator.generate --no-normal-anomalies --version v2_no_anomalies
python -m features.build --version v2_no_anomalies
python -m evaluation.e2_anomalies          # -> evaluation/results/e2/e2_summary.csv, rows E2-* in experiments/log.csv
```

In `e2_summary.csv` the columns without a prefix use the threshold chosen on v2 val for both models (only the
training data differs); the `own_thr_*` columns use each model's own val, as it would really be tuned: a model
trained without honest anomalies is also tuned without them, so its 1% promise breaks on real data.
