"""Regenerate holdout predictions from the saved TensorFlow artifacts."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import pandas as pd
import tensorflow as tf

from .pipeline import (
    FEATURE_NAMES,
    PredictionPolicy,
    apply_prediction_policy,
    build_static_features,
    load_split,
)
from .tensorflow_model import impute_non_finite, sequence_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/health-hack-sydney-australian-v3"),
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("models/healthhack_tensorflow.joblib"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/submission_tensorflow.csv"),
    )
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact = joblib.load(args.metadata)
    if artifact.get("schema_version") != 1:
        raise ValueError("Unsupported TensorFlow artifact schema.")
    if artifact.get("feature_names") != FEATURE_NAMES:
        raise ValueError("Model artifact features do not match this code version.")

    model_path = args.metadata.parent / artifact["model_path"]
    model = tf.keras.models.load_model(model_path, compile=False)
    patients = pd.read_csv(args.data_dir / "patients.csv", dtype="string")
    holdout = load_split(args.data_dir, "holdout")
    static = build_static_features(
        args.data_dir,
        "holdout",
        holdout.encounter_ids,
        patients,
        artifact["category_maps"],
    )
    features = sequence_features(holdout.vitals, static)
    impute_non_finite(features, artifact["feature_fill_values"])
    probabilities = model.predict(
        features, batch_size=args.batch_size, verbose=1
    ).reshape(-1, 4)
    policy = PredictionPolicy(**artifact["prediction_policy"])
    predictions, _ = apply_prediction_policy(
        probabilities, len(holdout.encounter_ids), policy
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
