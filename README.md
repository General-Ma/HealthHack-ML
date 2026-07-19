# HealthHack ML

Lightweight four-state time-series classifier for the HealthHack Sydney dataset.
It predicts normal (`0`), warning (`1`), crisis (`2`), and dead (`3`) for every
five-second observation.

## Approach

The data audit found 4,186 patient-disjoint encounters, each containing exactly
720 observations. The supplied labelled `test_data.csv` is therefore used as an
encounter-level validation set; a random row split would leak observations from
the same episode.

The selected model is scikit-learn's histogram gradient-boosted classifier. Its
45 compact features combine:

- current vital signs and encounter progress;
- change from the first two-minute patient baseline;
- five-minute trailing deviations and one-minute changes;
- age, BMI, pain score, and low-cardinality patient context;
- summary statistics from each encounter's ECG.

The model is intentionally smaller than a neural time-series architecture. The
dataset has only five dynamic channels and 2,930 training encounters, so boosted
trees fit the nonlinear clinical thresholds while reducing overfitting risk.
The prediction policy maximizes the asymmetric reward table supplied in
`AGENTS.md` for labels/actions 0–2. Label 3 is handled separately without
inventing an undocumented cost, using the observed fact that dead is an
absorbing state.

## Reproduce

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m healthhack_ml.train
```

Regenerate predictions from the saved model without retraining:

```bash
.venv/bin/python -m healthhack_ml.predict
```

Run the checks:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## Validation result

The final validation model achieved:

- raw four-class accuracy: **0.9127**;
- raw macro-F1: **0.8710**;
- policy macro-F1: **0.8755**;
- documented 0–2 reward: **128,740**, compared with **-556,544** for an
  always-normal prediction;
- policy recall: warning **0.8140**, crisis **0.8835**, dead **0.9913**.

Detailed metrics are in `outputs/validation_metrics.json`.

## Generated artifacts

- `models/healthhack_hgb.joblib` — final model fitted on train plus labelled test;
- `outputs/submission.csv` — 452,880 holdout predictions in sample format;
- `outputs/validation_metrics.json` — audit, validation, policy, and timing data.

Dataset files under `data/` are read-only inputs and are never modified.
