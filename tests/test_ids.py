import numpy as np
import pandas as pd

from ids.attack_mapping import markdown_table, technique_for
from ids.data import BENIGN, LABEL, clean, make_demo_data, normalise_label
from ids.train import evaluate, prepare
from ids.unseen_attack import run


def test_label_normalisation():
    assert normalise_label("Web Attack \ufffd XSS") == "Web Attack - XSS"


def test_clean_removes_inf_nan_duplicates_and_ids():
    df = pd.DataFrame({
        " Flow Duration": [1, 1, np.inf, 5, 7],
        " Flow ID": list("abcde"),
        " Label": [BENIGN, BENIGN, BENIGN, "PortScan", "PortScan"],
    })
    out = clean(df)
    assert "Flow ID" not in out.columns and "Flow Duration" in out.columns
    assert np.isfinite(out["Flow Duration"]).all()
    assert len(out) == 3  # inf row dropped, duplicate dropped


def test_binary_task_labels():
    X, y = prepare(make_demo_data(500), "binary")
    assert set(y.unique()) == {BENIGN, "ATTACK"} and LABEL not in X.columns


def test_pipeline_runs_on_demo_data():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    X, y = prepare(make_demo_data(2000), "binary")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
    model = RandomForestClassifier(n_estimators=30, random_state=0).fit(Xtr, ytr)
    m = evaluate(model, Xte, yte, sorted(y.unique()))
    assert 0 <= m["false_positive_rate"] <= 1 and m["attack_recall"] > 0.5


def test_unseen_attack_experiment_structure():
    res = run(make_demo_data(2500))
    assert res and all(0 <= v["recall_on_unseen_attack"] <= 1 for v in res.values())


def test_attack_mapping():
    assert technique_for("PortScan")[0] == "T1046"
    assert "T1110" in markdown_table(["FTP-Patator"])
