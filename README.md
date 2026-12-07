# ML-Based Network Intrusion Detection (CICIDS2017)

Trains and compares tree-based classifiers that flag attack traffic (DoS, port scan, brute force, web attacks) from network-flow features, maps detections to **MITRE ATT&CK**, and, importantly, **tests how the detector fails**.

## What is in here

| File | Purpose |
|---|---|
| `ids/data.py` | loads and cleans CICIDS2017 CSVs (inf/NaN removal, **de-duplication before splitting**, label fixes) |
| `ids/train.py` | trains Random Forest and Hist-Gradient-Boosting, writes metrics, confusion matrices, feature importance, saved model |
| `ids/unseen_attack.py` | leave-one-attack-out test: recall on an attack type the model has *never seen* |
| `ids/attack_mapping.py` | indicative label to MITRE ATT&CK technique table |
| `tests/` | unit tests (run offline on synthetic data) |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                                                # 6 tests, offline
python -m ids.train --demo --task binary                 # pipeline check on SYNTHETIC data
```

`--demo` data is synthetic. Its scores are meaningless; never quote them.

## Run on the real dataset

1. Download CICIDS2017 from the Canadian Institute for Cybersecurity (University of New Brunswick) dataset page: <https://www.unb.ca/cic/datasets/ids-2017.html>. Take the **MachineLearningCVE** CSVs (8 files, labelled flows).
2. Put the CSVs in `data/MachineLearningCVE/`.
3. Run:

```bash
python -m ids.train --task multiclass                    # all attack classes
python -m ids.train --task binary                        # attack vs benign
python -m ids.unseen_attack --max-rows 300000            # generalisation test
```

Add `--max-rows 300000` for a quick run on a laptop. Everything lands in `reports/`:
`metrics.json`, `confusion_*.png`, `feature_importance.png`, `attack_mapping.md`, `unseen_attack.json`.

## What to report (copy numbers from `reports/metrics.json`)

- **Binary task:** attack precision, attack recall, false-positive rate. In security the false-positive rate matters as much as recall, because a noisy detector gets ignored by SOC analysts.
- **Multiclass task:** macro-F1 and the per-class table. Rare classes (Heartbleed, Infiltration, SQL injection) have very few samples; say so.
- **Unseen-attack recall:** the honest number. Expect it to be much lower than the random-split score for some classes.

## Limitations (include these in your README and interview answer)

- **Random split optimism:** flows from the same attack run appear in both train and test, so scores are higher than real-world performance. The `unseen_attack` experiment shows the gap.
- **Dataset age and lab traffic:** CICIDS2017 was generated in a controlled testbed in 2017; modern traffic and encryption differ (**dataset drift**).
- **Class imbalance:** handled with class weights, not resampling; rare-class numbers are noisy.
- **ATT&CK mapping is indicative:** flow features show behaviour, not the exact technique.
- **No deployment:** this is an offline experiment, not a production IDS.

## References

- Sharafaldin, Lashkari, Ghorbani. *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization*, ICISSP 2018 (CICIDS2017)
- MITRE ATT&CK: <https://attack.mitre.org>
