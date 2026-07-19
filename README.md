# HealthHack ML

Lightweight four-state time-series classifier for the HealthHack Sydney dataset.
It predicts normal (`0`), warning (`1`), crisis (`2`), and dead (`3`) for every
five-second observation.

## Approach

The data audit found 4,186 patient-disjoint encounters, each containing exactly
720 observations. The supplied labelled `test_data.csv` is therefore used as an
encounter-level validation set; a random row split would leak observations from
the same episode.

The selected model is a validation-weighted ensemble: 70% regularized LightGBM
and 30% compact TensorFlow temporal CNN. Both components use 75 features that
combine:

- current vital signs and encounter progress;
- change from the first two-minute patient baseline;
- one- and five-minute trailing deviations, volatility, and changes;
- centred two- and five-minute context to distinguish sustained deterioration
  from brief abnormal readings;
- age, BMI, pain score, and low-cardinality patient context;
- summary statistics from each encounter's ECG.

LightGBM fits the nonlinear clinical thresholds particularly well around normal
and warning. The TensorFlow component is a 57,796-parameter residual dilated CNN
with a roughly 21-minute receptive field. Its asymmetric auxiliary loss follows
the supplied reward table, assigning extra training cost to crisis probability
placed on normal. Ten capped epochs took 128 seconds for validation training on
the available CPU; the final train-plus-test refit took 145 seconds.

TensorFlow alone improved raw accuracy but did not satisfy both safety constraints.
Blending its smoother temporal probabilities with LightGBM did: candidate neural
weights of 20%, 30%, 40%, and 50% were evaluated on the patient-disjoint validation
set, and 30% had the highest constrained reward.

The prediction policy uses the asymmetric reward table supplied in `AGENTS.md`
for labels/actions 0–2. It constrains normal false alarms to 4.0% and
crisis-as-normal errors to 0.3%, then maximizes reward within those safety
bounds. A transition penalty removes short alarm bursts. Label 3 is handled
separately without inventing an undocumented cost, using the observed fact that
dead is an absorbing state.

## Reproduce

TensorFlow 2.21 requires Python 3.13 in this environment. The complete selected
pipeline can be reproduced in one CPU environment:

```bash
python3.13 -m venv .venv-tf
.venv-tf/bin/python -m pip install -r requirements-tensorflow.txt
.venv-tf/bin/python -m healthhack_ml.train \
  --validation-probabilities outputs/lgbm_validation_probabilities.npz
.venv-tf/bin/python -m healthhack_ml.train_tensorflow
.venv-tf/bin/python -m healthhack_ml.build_hybrid
.venv-tf/bin/python -m healthhack_ml.predict_hybrid
```

Regenerate predictions from the saved model without retraining:

```bash
.venv-tf/bin/python -m healthhack_ml.predict_hybrid
```

Run the checks:

```bash
.venv-tf/bin/python -m unittest discover -s tests -v
```

## Validation result

The selected hybrid improves both prior tree models:

| Metric | Histogram trees | LightGBM | Selected hybrid |
| --- | ---: | ---: | ---: |
| Raw four-class accuracy | 0.9127 | 0.9376 | **0.9453** |
| Policy macro-F1 | 0.8755 | 0.9060 | **0.9219** |
| Normal false alarms | 22,322 | 13,416 | **11,657** |
| Crisis predicted normal | 90 | 78 | **45** |
| Crisis recall | 0.8835 | 0.9304 | **0.9381** |
| Documented 0–2 reward | 128,740 | 152,457 | **169,142** |

Relative to LightGBM, the hybrid raises documented reward by **10.9%**, lowers
false alarms by **13.1%**, and lowers crisis-as-normal errors by **42.3%**.
Always predicting normal scores **-556,544**.

Detailed selected-model metrics are in
`outputs/hybrid_validation_metrics.json`; standalone TensorFlow metrics are in
`outputs/tensorflow_validation_metrics.json`.

## Generated artifacts

- `models/healthhack_lgbm.joblib` — final LightGBM component;
- `models/healthhack_tensorflow.keras` — final temporal CNN component;
- `models/healthhack_tensorflow.joblib` — TensorFlow preprocessing metadata;
- `models/healthhack_hybrid.joblib` — selected blend and prediction policy;
- `outputs/submission.csv` — final 452,880-row hybrid prediction file;
- `outputs/hybrid_validation_metrics.json` — selected-model validation audit;
- `outputs/tensorflow_validation_metrics.json` — standalone temporal CNN audit.

Dataset files under `data/` are read-only inputs and are never modified.
