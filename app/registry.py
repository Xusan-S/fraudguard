"""Models the app can use. Every model follows contract 5:

    scorer = module.load(path)          # once, at start-up; nothing is trained here
    p = scorer.score(history, txn)      # probability of fraud, 0..1
    blocked = p > scorer.threshold      # threshold chosen on val (at most 1% of honest operations blocked)

The app does not know what is inside a model. A model whose file is missing or whose library is
not installed is shown as unavailable instead of crashing the app.
"""
import importlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # repository root: works from any folder

# name: (module with load(path), saved model file, label on the page)
MODELS = {
    "rules": ("models.rules", "artifacts/rules.json", "Rules (baseline)"),
    "logreg": ("models.classic", "artifacts/logreg.pkl", "Logistic regression"),
    "tree": ("models.classic", "artifacts/tree.pkl", "Decision tree"),
    "mlp": ("models.mlp_numpy", "artifacts/mlp.npz", "MLP (our NumPy network)"),
    "gru": ("models.gru_scorer", "artifacts/gru.pt", "GRU (history of operations)"),
}
DEFAULT_ORDER = ["gru", "logreg", "rules"]  # start model: the final one (GRU, chosen on val); FRAUDGUARD_MODEL overrides


class Registry:
    def __init__(self, specs=MODELS, default=None):
        self.specs = specs
        self.scorers, self.errors = {}, {}
        for name, (module, path, _) in specs.items():
            path = str(ROOT / path)
            if not os.path.exists(path):
                self.errors[name] = f"no file {os.path.relpath(path, ROOT)}"
                continue
            try:
                scorer = importlib.import_module(module).load(path)
                float(scorer.threshold)  # every model must bring its own threshold
                self.scorers[name] = scorer
            except Exception as e:  # missing library, old file format, ...
                self.errors[name] = f"{type(e).__name__}: {e}"
        order = [default or os.environ.get("FRAUDGUARD_MODEL")] + DEFAULT_ORDER + list(self.scorers)
        self.current = next((n for n in order if n in self.scorers), None)

    def select(self, name):
        if name not in self.scorers:
            raise KeyError(self.errors.get(name, f"unknown model '{name}'"))
        self.current = name

    def get(self):
        if self.current is None:
            raise RuntimeError("no model is available: put a trained model into artifacts/")
        return self.current, self.scorers[self.current]

    def describe(self):
        return [{"name": name, "label": label, "available": name in self.scorers,
                 "selected": name == self.current,
                 "threshold": float(self.scorers[name].threshold) if name in self.scorers else None,
                 "error": self.errors.get(name)}
                for name, (_, _, label) in self.specs.items()]
