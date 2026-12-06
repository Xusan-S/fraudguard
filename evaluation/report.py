"""Final comparison table and charts for slide 6 (Experiments & Results).

    python -m evaluation.report --version v2 --models rules logreg tree mlp gru_s2:GRU

A model is given as <predictions name>[:<label on the slide>]; files are
predictions/<name>_<version>_<split>.csv (contract 4). All numbers come from
evaluation/evaluate.py, so they are the same as in the main comparison table.

Writes evaluation/results/final/:
    comparison_<version>.csv / .md   one row per model + the "always honest" baseline:
                                     val PR-AUC (used to choose the final model), test metrics
    by_scenario_<version>.csv        recall per fraud scenario
    pr_auc_<version>.png             PR-AUC on known vs new fraud schemes
    recall_by_scenario_<version>.png heatmap: share of each scheme caught at 1% FPR
    false_blocks_<version>.png       heatmap: honest unusual operations blocked by mistake
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")  # no window, only files
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evaluation.evaluate import join, load_labels, load_predictions, pr_auc  # noqa: E402
from evaluation.evaluate import run as evaluate_run  # noqa: E402

OUT_DIR = "evaluation/results/final"
LABELS = {"rules": "Rules", "logreg": "Logistic regression", "tree": "Decision tree",
          "mlp": "MLP", "gru": "GRU"}
TOP_ANOMALIES = 8  # columns on the slide chart
SEEN = ["ato_cashout", "card_testing", "loan_in_your_name", "sim_swap"]
UNSEEN = ["investment_scam", "slow_drain", "social_engineering"]

# Validated reference palette (dataviz skill): categorical slots 1-2, sequential ramps
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"
BLUE_RAMP = ["#f7fbff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
ORANGE_RAMP = ["#fff8f3", "#fde0cc", "#fbc29e", "#f8a06e", "#f47230", "#d95a1a", "#b34612", "#83320c"]


def parse_models(specs):
    """'gru_s2:GRU' -> ('gru_s2', 'GRU'); 'logreg' -> ('logreg', 'Logistic regression')."""
    out = []
    for spec in specs:
        name, _, label = spec.partition(":")
        out.append((name, label or LABELS.get(name, name)))
    return out


def comparison_table(version, models, data_dir="data", pred_dir="predictions"):
    labels = load_labels(version, data_dir)
    names = [n for n, _ in models]
    main, by_scenario = evaluate_run(version, names, data_dir, pred_dir, OUT_DIR)
    main = main.set_index("model")

    rows = []
    test = labels[labels["split"].isin(["test_seen", "test_unseen"])]
    val = labels[labels["split"] == "val"]
    rows.append({  # "always honest": every operation gets the same score
        "model": "Baseline: always honest",
        "val_pr_auc": val["is_fraud"].mean(),
        "accuracy_test": 1 - test["is_fraud"].mean(),
        "pr_auc_seen": labels.loc[labels["split"] == "test_seen", "is_fraud"].mean(),
        "pr_auc_unseen": labels.loc[labels["split"] == "test_unseen", "is_fraud"].mean(),
        "recall_seen": 0.0, "recall_unseen": 0.0, "false_blocks_honest_unusual": 0.0,
    })
    for name, label in models:
        if name not in main.index:
            continue
        r = main.loc[name]
        val_pred = join(labels, load_predictions(os.path.join(pred_dir, f"{name}_{version}_val.csv")), "val")
        rows.append({
            "model": label,
            "val_pr_auc": pr_auc(val_pred["is_fraud"], val_pred["score"]),
            "accuracy_test": float("nan"),
            "pr_auc_seen": r["pr_auc_test_seen"], "pr_auc_unseen": r["pr_auc_test_unseen"],
            "recall_seen": r["recall_fpr1_test_seen"], "recall_unseen": r["recall_fpr1_test_unseen"],
            "false_blocks_honest_unusual": r.get("fpr_normal_anomalies", float("nan")),
            # the app's rule (block only score > threshold); differs only for models with many ties
            "recall_seen_app": r.get("recall_strict_test_seen", float("nan")),
            "recall_unseen_app": r.get("recall_strict_test_unseen", float("nan")),
            "fpr_seen_app": r.get("fpr_strict_test_seen", float("nan")),
        })
    table = pd.DataFrame(rows)
    models_only = table.iloc[1:]
    best = models_only["val_pr_auc"].idxmax()  # chosen on VAL only
    table["selected"] = ["yes" if i == best else "" for i in table.index]

    label_of = dict(models)
    if not by_scenario.empty:
        by_scenario.index = [label_of.get(i, i) for i in by_scenario.index]
    return table, by_scenario


def to_markdown(table):
    def pct(x):
        return "—" if pd.isna(x) else f"{100 * x:.1f}%"

    def num(x):
        return "—" if pd.isna(x) else f"{x:.3f}"

    lines = ["| Model | Val PR-AUC (selection) | PR-AUC known schemes | PR-AUC new schemes | "
             "Recall @1% FPR known | Recall @1% FPR new | Honest unusual ops blocked | Selected |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for _, r in table.iterrows():
        name = r["model"] + (f" (accuracy {100 * r['accuracy_test']:.1f}%)" if not pd.isna(r["accuracy_test"]) else "")
        lines.append(f"| {name} | {num(r['val_pr_auc'])} | {num(r['pr_auc_seen'])} | {num(r['pr_auc_unseen'])} | "
                     f"{pct(r['recall_seen'])} | {pct(r['recall_unseen'])} | "
                     f"{pct(r['false_blocks_honest_unusual'])} | {'✓' if r['selected'] else ''} |")
    lines.append("")
    lines.append("Selection uses val only. Recall is measured with 1% of honest operations blocked on val.")
    for _, r in table.iterrows():
        gap = r.get("recall_seen", 0) - r.get("recall_seen_app", r.get("recall_seen", 0))
        gap_new = r.get("recall_unseen", 0) - r.get("recall_unseen_app", r.get("recall_unseen", 0))
        if pd.notna(gap) and max(gap, gap_new) > 0.005:  # only where the app's strict rule really differs
            lines.append(
                f"{r['model']}: few distinct scores, many operations exactly at the threshold. The table blocks a share "
                f"of them to reach exactly 1%; the app blocks only scores above the threshold, so in the app it blocks "
                f"{pct(r['fpr_seen_app'])} of honest operations and catches {pct(r['recall_seen_app'])} (known) / "
                f"{pct(r['recall_unseen_app'])} (new).")
    return "\n".join(lines) + "\n"


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_2, length=0)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_color(TEXT)


def chart_pr_auc(table, path):
    t = table.iloc[1:]  # models only
    x = np.arange(len(t))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=200)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for offset, col, color, name in [(-w / 2 - 0.01, "pr_auc_seen", BLUE, "Known fraud schemes (test_seen)"),
                                     (w / 2 + 0.01, "pr_auc_unseen", ORANGE, "New fraud schemes (test_unseen)")]:
        bars = ax.bar(x + offset, t[col], w, color=color, label=name)
        for b, v in zip(bars, t[col]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=9, color=TEXT)
    # a model that guesses at random gets PR-AUC = share of fraud, not 0.5
    base = table.iloc[0][["pr_auc_seen", "pr_auc_unseen"]].mean()
    ax.axhline(base, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)),
               label=f"Random guessing = share of fraud ({base:.3f})")
    ax.set_xticks(x, t["model"])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("PR-AUC (higher is better)", color=TEXT_2)
    ax.set_title("Known schemes are caught well, new schemes are not", loc="left", color=TEXT,
                 fontsize=12, pad=48)
    handles, names = ax.get_legend_handles_labels()
    order = [i for i, n in enumerate(names) if not n.startswith("Random")] + \
            [i for i, n in enumerate(names) if n.startswith("Random")]
    ax.legend([handles[i] for i in order], [names[i] for i in order], frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=9,
              labelcolor=TEXT, borderaxespad=0.2)
    style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def heatmap(df, path, title, ramp, note, groups=None):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("ramp", ramp)
    values = df.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(1.1 * df.shape[1] + 2.6, 0.55 * df.shape[0] + 1.6), dpi=200)
    ax.imshow(values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, f"{100 * v:.0f}%", ha="center", va="center", fontsize=9,
                    color="white" if v > 0.55 else TEXT)
    ax.set_xticks(range(df.shape[1]), [c.replace("_", " ") for c in df.columns], rotation=30, ha="right")
    ax.set_yticks(range(df.shape[0]), df.index)
    ax.set_xticks(np.arange(-0.5, df.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, df.shape[0]), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)  # 2px surface gap between cells
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    pad = 6
    if groups:  # e.g. [("Known schemes", 4), ("New schemes (never in training)", 3)]
        start = 0
        for name, width in groups:
            ax.text(start - 0.5 + width / 2, -0.62, name, ha="center", va="bottom", fontsize=10,
                    color=TEXT, fontweight="bold")
            if start > 0:
                ax.axvline(start - 0.5, color=TEXT, linewidth=2.5)
            start += width
        pad = 26
    ax.set_title(title, loc="left", color=TEXT, fontsize=12, pad=pad)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_color(TEXT)
    fig.text(0.01, 0.01, note, fontsize=8, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main(version, model_specs, data_dir="data", pred_dir="predictions"):
    models = parse_models(model_specs)
    os.makedirs(OUT_DIR, exist_ok=True)
    table, by_scenario = comparison_table(version, models, data_dir, pred_dir)
    table.to_csv(os.path.join(OUT_DIR, f"comparison_{version}.csv"), index=False)
    md = to_markdown(table)
    with open(os.path.join(OUT_DIR, f"comparison_{version}.md"), "w") as f:
        f.write(md)
    chart_pr_auc(table, os.path.join(OUT_DIR, f"pr_auc_{version}.png"))

    if not by_scenario.empty:
        flat = by_scenario.copy()
        flat.columns = [scenario for _, scenario in flat.columns]
        order = [c for c in SEEN + UNSEEN if c in flat.columns]
        flat = flat[order].reindex([label for _, label in models if label in flat.index])
        flat.to_csv(os.path.join(OUT_DIR, f"by_scenario_{version}.csv"))
        n_seen = len([c for c in SEEN if c in order])
        heatmap(flat, os.path.join(OUT_DIR, f"recall_by_scenario_{version}.png"),
                "Share of each fraud scheme caught (1% of honest operations blocked)", BLUE_RAMP,
                "New schemes never appear in training data (test_unseen users only).",
                groups=[("Known schemes", n_seen), ("New schemes", len(order) - n_seen)])

    anomalies_path = os.path.join(OUT_DIR, f"false_blocks_by_anomaly_{version}.csv")
    if os.path.exists(anomalies_path):
        fb = pd.read_csv(anomalies_path, index_col=0)
        label_of = dict(models)
        fb.index = [label_of.get(i, i) for i in fb.index]
        fb = fb.reindex([label for _, label in models if label in fb.index])
        fb = fb[fb.max().sort_values(ascending=False).index]  # most problematic types first
        shown, rest = fb.iloc[:, :TOP_ANOMALIES], fb.iloc[:, TOP_ANOMALIES:]
        note = "Share of honest operations of each type that the model blocks at its 1% FPR threshold."
        if rest.shape[1]:
            note += (f" Other {rest.shape[1]} types: at most {100 * rest.to_numpy().max():.0f}% "
                     f"(all types in false_blocks_by_anomaly_{version}.csv).")
        heatmap(shown, os.path.join(OUT_DIR, f"false_blocks_{version}.png"),
                "Honest but unusual operations blocked by mistake", ORANGE_RAMP, note)

    print(md)
    print(f"Saved to {OUT_DIR}/")
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Final comparison table and charts for slide 6")
    p.add_argument("--version", default="v2")
    p.add_argument("--models", nargs="+", default=["rules", "logreg", "tree", "mlp", "gru"],
                   help="<predictions name>[:<label>], e.g. gru_s2:GRU")
    a = p.parse_args()
    main(a.version, a.models)
