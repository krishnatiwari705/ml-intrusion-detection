"""Loading and cleaning the CICIDS2017 'MachineLearningCVE' CSVs (or synthetic demo data)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

LABEL = "Label"
BENIGN = "BENIGN"
DROP_COLS = ["Flow ID", "Source IP", "Source Port", "Destination IP", "Timestamp", "Protocol"]


def normalise_label(label: str) -> str:
    """Fix the mangled en-dash in 'Web Attack <?> XSS' style labels."""
    return re.sub(r"[^\x20-\x7E]+", "-", str(label)).strip()


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Strip headers, drop IDs, remove inf/NaN, de-duplicate and normalise labels.

    De-duplication happens BEFORE the train/test split: duplicated flows landing on both
    sides are a classic source of inflated scores on this dataset.
    """
    df = df.copy()
    df.columns = df.columns.str.strip()
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    df[LABEL] = df[LABEL].map(normalise_label)
    features = [c for c in df.columns if c != LABEL]
    df[features] = df[features].apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    return df.drop_duplicates().reset_index(drop=True)


def load_cicids(data_dir: str, max_rows: int | None = None, seed: int = 42) -> pd.DataFrame:
    files = sorted(Path(data_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files in {data_dir}. Download CICIDS2017 'MachineLearningCVE' first (see README).")
    df = clean(pd.concat((pd.read_csv(f, encoding="latin-1", low_memory=False) for f in files), ignore_index=True))
    if max_rows and len(df) > max_rows:
        # stratified sample keeps rare attack classes
        df = df.groupby(LABEL, group_keys=False).apply(
            lambda g: g.sample(max(1, int(len(g) * max_rows / len(df))), random_state=seed)
        ).reset_index(drop=True)
    return df


def make_demo_data(n: int = 6000, seed: int = 0) -> pd.DataFrame:
    """SYNTHETIC data with CICIDS-like column names, for testing the pipeline only.

    Metrics from this data mean nothing. Never put them in a report or on a resume.
    """
    rng = np.random.default_rng(seed)
    classes = {BENIGN: 0.70, "DoS Hulk": 0.10, "PortScan": 0.08, "FTP-Patator": 0.06, "Web Attack - XSS": 0.06}
    labels = rng.choice(list(classes), size=n, p=list(classes.values()))
    cols = ["Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
            "Flow Bytes/s", "Flow Packets/s", "Fwd Packet Length Mean", "SYN Flag Count",
            "ACK Flag Count", "Average Packet Size", "Init_Win_bytes_forward", "Idle Mean"]
    centres = {
        BENIGN: [443, 5e4, 10, 8, 2e4, 80, 200, 0.1, 0.8, 250, 8000, 1e4],
        "DoS Hulk": [80, 8e6, 6, 1, 400, 3, 40, 0.1, 0.9, 60, 256, 5e6],
        "PortScan": [22, 20, 1, 1, 1e5, 5e4, 0, 1.0, 0.0, 6, 1024, 0],
        "FTP-Patator": [21, 4e4, 12, 11, 3e3, 200, 20, 0.2, 0.9, 30, 29200, 200],
        "Web Attack - XSS": [80, 9e5, 14, 10, 5e3, 20, 300, 0.2, 0.9, 400, 8192, 8e4],
    }
    rows = []
    for lab in labels:
        base = np.array(centres[lab], dtype=float)
        rows.append(base * rng.lognormal(0, 0.9, size=len(base)))
    df = pd.DataFrame(rows, columns=cols)
    df[LABEL] = labels
    return df
