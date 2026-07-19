# HealthHack ML

Lightweight four-state time-series classifier for the HealthHack Sydney dataset.
It predicts normal (`0`), warning (`1`), crisis (`2`), and dead (`3`) for every
five-second observation.

## Approach

The data audit found 4,186 patient-disjoint encounters, each containing exactly
720 observations. The supplied labelled `test_data.csv` is therefore used as an
encounter-level validation set; a random row split would leak observations from
the same episode.

The selected model is a regularized LightGBM classifier. Its 75 compact features
combine:

- current vital signs and encounter progress;
- change from the first two-minute patient baseline;
- one- and five-minute trailing deviations, volatility, and changes;
- centred two- and five-minute context to distinguish sustained deterioration
  from brief abnormal readings;
- age, BMI, pain score, and low-cardinality patient context;
- summary statistics from each encounter's ECG.

The model is intentionally smaller than a neural time-series architecture. The
dataset has only five dynamic channels and 2,930 training encounters, so boosted
trees fit the nonlinear clinical thresholds while reducing overfitting risk.
Early stopping selects the tree count on patient-disjoint validation data.

The prediction policy uses the asymmetric reward table supplied in `AGENTS.md`
for labels/actions 0–2. It constrains normal false alarms to 4.5% and
crisis-as-normal errors to 0.3%, then maximizes reward within those safety
bounds. A transition penalty removes short alarm bursts. Label 3 is handled
separately without inventing an undocumented cost, using the observed fact that
dead is an absorbing state.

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

The improved model materially dominates the previous histogram-gradient model:

| Metric | Previous | Improved |
| --- | ---: | ---: |
| Raw four-class accuracy | 0.9127 | **0.9376** |
| Policy macro-F1 | 0.8755 | **0.9060** |
| Normal false alarms | 22,322 | **13,416** |
| Crisis predicted normal | 90 | **78** |
| Crisis recall | 0.8835 | **0.9304** |
| Documented 0–2 reward | 128,740 | **152,457** |

The improved documented reward is **18.4%** higher, while false alarms are
**39.9%** lower. Always predicting normal scores **-556,544**.

Detailed metrics are in `outputs/validation_metrics.json`.

## Generated artifacts

- `models/healthhack_lgbm.joblib` — final model fitted on train plus labelled test;
- `outputs/submission.csv` — 452,880 holdout predictions in sample format;
- `outputs/validation_metrics.json` — audit, validation, policy, and timing data.

Dataset files under `data/` are read-only inputs and are never modified.
