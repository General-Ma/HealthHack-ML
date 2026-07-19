"""Regenerate final holdout predictions from the selected hybrid artifacts."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import pandas as pd
import tensorflow as tf

from .hybrid import blend_probabilities
from .pipeline import (
    FEATURE_NAMES,
    ROWS_PER_ENCOUNTER,
    PredictionPolicy,
    apply_prediction_policy,
    build_features,
    build_static_features,
    load_split,
)
from .tensorflow_model import impute_non_finite


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/health-hack-sydney-australian-v3"),
    )
    parser.add_argument(
        "--metadata", type=Path, default=Path("models/healthhack_hybrid.joblib")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/submission.csv")
    )
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    hybrid = joblib.load(args.metadata)
    if hybrid.get("schema_version") != 1:
        raise ValueError("Unsupported hybrid artifact schema.")
    if hybrid.get("feature_names") != FEATURE_NAMES:
        raise ValueError("Hybrid artifact features do not match this code version.")

    lightgbm_artifact = joblib.load(
        args.metadata.parent / hybrid["lightgbm_model_path"]
    )
    tensorflow_metadata = joblib.load(
        args.metadata.parent / hybrid["tensorflow_metadata_path"]
    )
    if lightgbm_artifact.get("feature_names") != FEATURE_NAMES:
        raise ValueError("LightGBM artifact features do not match.")
    if tensorflow_metadata.get("feature_names") != FEATURE_NAMES:
        raise ValueError("TensorFlow artifact features do not match.")
    if lightgbm_artifact["category_maps"] != tensorflow_metadata["category_maps"]:
        raise ValueError("Component category mappings do not match.")

    patients = pd.read_csv(args.data_dir / "patients.csv", dtype="string")
    holdout = load_split(args.data_dir, "holdout")
    static = build_static_features(
        args.data_dir,
        "holdout",
        holdout.encounter_ids,
        patients,
        lightgbm_artifact["category_maps"],
    )
    features = build_features(holdout.vitals, static)
    lightgbm_probabilities = lightgbm_artifact["model"].predict_proba(features)

    sequence_features = features.reshape(
        len(holdout.encounter_ids), ROWS_PER_ENCOUNTER, -1
    )
    impute_non_finite(
        sequence_features, tensorflow_metadata["feature_fill_values"]
    )
    tensorflow_model_path = (
        args.metadata.parent / tensorflow_metadata["model_path"]
    )
    tensorflow_model = tf.keras.models.load_model(
        tensorflow_model_path, compile=False
    )
    tensorflow_probabilities = tensorflow_model.predict(
        sequence_features, batch_size=args.batch_size, verbose=1
    ).reshape(-1, 4)
    probabilities = blend_probabilities(
        lightgbm_probabilities,
        tensorflow_probabilities,
        hybrid["tensorflow_weight"],
    )
    policy = PredictionPolicy(**hybrid["prediction_policy"])
    predictions, _ = apply_prediction_policy(
        probabilities, len(holdout.encounter_ids), policy
    )

    submission = pd.read_csv(args.data_dir / "sample_submission.csv")
    if submission.columns.tolist() != ["ID", "predicted_label"]:
        raise ValueError("Unexpected sample submission columns.")
    if len(submission) != len(predictions):
        raise ValueError("Prediction count does not match sample submission.")
    submission["predicted_label"] = predictions
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False)
    print(f"Saved {len(submission)} hybrid predictions to {args.output}")


if __name__ == "__main__":
    main()
