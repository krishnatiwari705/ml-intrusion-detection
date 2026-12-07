"""How well does a detector catch an attack type it has never seen?

For each attack class X: train on BENIGN + all other attacks, then measure recall on X.
Random train/test splits hide this weakness; this experiment exposes it.

    python -m ids.unseen_attack --data-dir data/MachineLearningCVE --max-rows 300000
    python -m ids.unseen_attack --demo
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from .data import BENIGN, LABEL, load_cicids, make_demo_data


def run(df, seed: int = 42) -> dict:
    results = {}
    attacks = [a for a in df[LABEL].unique() if a != BENIGN and (df[LABEL] == a).sum() >= 20]
    for held_out in attacks:
        train_df = df[df[LABEL] != held_out]
        test_attack = df[df[LABEL] == held_out]
        benign = train_df[train_df[LABEL] == BENIGN]
        _, benign_test = train_test_split(benign, test_size=0.2, random_state=seed)
        train_df = train_df.drop(benign_test.index)

        y_train = (train_df[LABEL] != BENIGN).astype(int)
        clf = RandomForestClassifier(n_estimators=100, n_jobs=-1, class_weight="balanced_subsample", random_state=seed)
        clf.fit(train_df.drop(columns=[LABEL]), y_train)

        recall = clf.predict(test_attack.drop(columns=[LABEL])).mean()
        fpr = clf.predict(benign_test.drop(columns=[LABEL])).mean()
        results[held_out] = {"recall_on_unseen_attack": round(float(recall), 4), "false_positive_rate": round(float(fpr), 4)}
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/MachineLearningCVE")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()

    df = make_demo_data() if args.demo else load_cicids(args.data_dir, args.max_rows)
    res = run(df)
    Path(args.out).mkdir(exist_ok=True)
    (Path(args.out) / "unseen_attack.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    for k, v in res.items():
        print(f"{k:28s} recall={v['recall_on_unseen_attack']:.2f}  FPR={v['false_positive_rate']:.3f}")


if __name__ == "__main__":
    main()
