"""Load the saved model artifact and regenerate holdout predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .pipeline import (
    FEATURE_NAMES,
    PredictionPolicy,
    apply_prediction_policy,
    build_features,
    build_static_features,
    load_split,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/health-hack-sydney-australian-v3"),
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/healthhack_lgbm_conservative.joblib"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/submission_false_alarm_reduced.csv"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact = joblib.load(args.model)
    if artifact.get("schema_version") != 3:
        raise ValueError("Unsupported model artifact schema.")
    if artifact.get("feature_names") != FEATURE_NAMES:
        raise ValueError("Model artifact features do not match this code version.")

    patients = pd.read_csv(args.data_dir / "patients.csv", dtype="string")
    holdout = load_split(args.data_dir, "holdout")
    static = build_static_features(
        args.data_dir,
        "holdout",
        holdout.encounter_ids,
        patients,
        artifact["category_maps"],
    )
    features = build_features(holdout.vitals, static)
    probabilities = artifact["model"].predict_proba(features)
    alarm_probabilities = artifact["alarm_model"].predict_proba(features)[:, 1]
    policy = PredictionPolicy(**artifact["prediction_policy"])
    predictions, _ = apply_prediction_policy(
        probabilities, len(holdout.encounter_ids), policy, alarm_probabilities
    )

    submission = pd.read_csv(args.data_dir / "sample_submission.csv")
    if len(submission) != len(predictions):
        raise ValueError("Prediction count does not match sample submission.")
    submission["predicted_label"] = predictions
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False)
    print(f"Saved {len(submission)} predictions to {args.output}")


if __name__ == "__main__":
    main()
