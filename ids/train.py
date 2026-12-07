"""Train and compare classifiers for network intrusion detection.

    python -m ids.train --data-dir data/MachineLearningCVE --task multiclass
    python -m ids.train --demo            # synthetic data, pipeline check only
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split

from .attack_mapping import markdown_table
from .data import BENIGN, LABEL, load_cicids, make_demo_data


def build_models(seed: int) -> dict:
    return {
        "random_forest": RandomForestClassifier(n_estimators=200, n_jobs=-1, class_weight="balanced_subsample", random_state=seed),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=200, random_state=seed),
    }


def prepare(df, task: str):
    y = df[LABEL] if task == "multiclass" else (df[LABEL] != BENIGN).map({True: "ATTACK", False: BENIGN})
    return df.drop(columns=[LABEL]), y


def evaluate(model, X_test, y_test, labels) -> dict:
    pred = model.predict(X_test)
    p, r, f1, _ = precision_recall_fscore_support(y_test, pred, average="macro", zero_division=0)
    out = {"macro_precision": p, "macro_recall": r, "macro_f1": f1, "accuracy": float((pred == y_test).mean())}
    if set(labels) == {BENIGN, "ATTACK"}:
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[BENIGN, "ATTACK"]).ravel()
        out.update({"attack_precision": tp / max(tp + fp, 1), "attack_recall": tp / max(tp + fn, 1),
                    "false_positive_rate": fp / max(fp + tn, 1)})
    return out


def save_plots(model, X_test, y_test, labels, name: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, labels=labels, ax=ax,
                                          xticks_rotation=45, normalize="true", values_format=".2f", colorbar=False)
    ax.set_title(f"{name}: confusion matrix (row-normalised)")
    fig.tight_layout()
    fig.savefig(out / f"confusion_{name}.png", dpi=150)
    plt.close(fig)


def save_importance(model, columns, out: Path) -> None:
    imp = getattr(model, "feature_importances_", None)
    if imp is None:
        return
    order = np.argsort(imp)[-15:]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(np.array(columns)[order], imp[order])
    ax.set_title("Top 15 features (random forest)")
    fig.tight_layout()
    fig.savefig(out / "feature_importance.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/MachineLearningCVE")
    ap.add_argument("--demo", action="store_true", help="use synthetic data (pipeline check only)")
    ap.add_argument("--task", choices=["binary", "multiclass"], default="multiclass")
    ap.add_argument("--max-rows", type=int, default=None, help="stratified subsample for quick runs")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    Path("models").mkdir(exist_ok=True)

    df = make_demo_data(seed=args.seed) if args.demo else load_cicids(args.data_dir, args.max_rows, args.seed)
    if args.demo:
        print("WARNING: synthetic demo data. These metrics are NOT results.")
    print(f"Rows after cleaning: {len(df):,}\n{df[LABEL].value_counts().to_string()}\n")

    X, y = prepare(df, args.task)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=args.seed)
    labels = sorted(y.unique())

    summary = {"task": args.task, "demo_data": args.demo, "rows": len(df), "models": {}}
    best_name, best_f1, best_model = None, -1.0, None
    for name, model in build_models(args.seed).items():
        model.fit(X_train, y_train)
        metrics = evaluate(model, X_test, y_test, labels)
        summary["models"][name] = metrics
        print(f"== {name} ==\n{classification_report(y_test, model.predict(X_test), zero_division=0)}")
        save_plots(model, X_test, y_test, labels, name, out)
        if metrics["macro_f1"] > best_f1:
            best_name, best_f1, best_model = name, metrics["macro_f1"], model

    save_importance(build_models(args.seed)["random_forest"].fit(X_train, y_train), list(X.columns), out)
    joblib.dump({"model": best_model, "columns": list(X.columns), "labels": labels}, f"models/{best_name}.joblib")
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.task == "multiclass":
        (out / "attack_mapping.md").write_text(markdown_table([l for l in labels if l != BENIGN]) + "\n", encoding="utf-8")
    print(f"Best model by macro-F1: {best_name} ({best_f1:.3f}). Reports in {out}/")


if __name__ == "__main__":
    main()
