"""Train, validate, persist, and predict with the compact TensorFlow model."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
import sklearn
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    recall_score,
)

from .pipeline import (
    CLASS_NAMES,
    FEATURE_NAMES,
    ROWS_PER_ENCOUNTER,
    PredictionPolicy,
    apply_prediction_policy,
    build_category_maps,
    build_static_features,
    documented_reward_score,
    load_split,
    tune_prediction_policy,
)
from .tensorflow_model import (
    feature_statistics,
    history_as_json,
    impute_non_finite,
    make_temporal_model,
    model_description,
    sequence_features,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/health-hack-sydney-australian-v3"),
    )
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--max-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--max-false-alarm-rate", type=float, default=0.04)
    parser.add_argument("--max-crisis-as-normal-rate", type=float, default=0.003)
    return parser.parse_args()


def classification_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "weighted_f1": float(f1_score(labels, predictions, average="weighted")),
        "recall_by_class": {
            CLASS_NAMES[index]: float(value)
            for index, value in enumerate(
                recall_score(labels, predictions, labels=[0, 1, 2, 3], average=None)
            )
        },
        "confusion_matrix": confusion_matrix(
            labels, predictions, labels=[0, 1, 2, 3]
        ).tolist(),
    }
    if probabilities is not None:
        result["log_loss"] = float(
            log_loss(labels, probabilities, labels=[0, 1, 2, 3])
        )
    return result


def label_distribution(labels: np.ndarray) -> dict[str, int]:
    values, counts = np.unique(labels, return_counts=True)
    return {CLASS_NAMES[int(value)]: int(count) for value, count in zip(values, counts)}


def make_sample_weights(labels: np.ndarray) -> np.ndarray:
    """Slightly protect normal and crisis rows without aggressively rebalancing."""

    class_weights = np.array([1.2, 1.0, 1.5, 1.0], dtype=np.float32)
    return class_weights[labels]


def validation_report(
    labels: np.ndarray,
    probabilities: np.ndarray,
    predictions: np.ndarray,
    utility_actions: np.ndarray,
    policy: PredictionPolicy,
    policy_tuning: dict[str, float | int],
) -> dict[str, Any]:
    raw_predictions = probabilities.argmax(axis=1).astype(np.int8)
    documented_mask = labels < 3
    documented_labels = labels[documented_mask]
    return {
        "raw_argmax": classification_metrics(
            labels, raw_predictions, probabilities
        ),
        "competition_policy": classification_metrics(labels, predictions),
        "prediction_policy": policy.to_dict(),
        "policy_tuning": policy_tuning,
        "documented_reward": {
            "scope": "True labels/actions 0-2 only; no cost was invented for label 3.",
            "competition_policy": documented_reward_score(
                documented_labels, utility_actions[documented_mask]
            ),
            "argmax_0_to_2": documented_reward_score(
                documented_labels,
                probabilities[documented_mask, :3].argmax(axis=1),
            ),
            "always_normal": documented_reward_score(
                documented_labels, np.zeros_like(documented_labels)
            ),
        },
    }


def main() -> None:
    args = parse_args()
    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.outputs_dir.mkdir(parents=True, exist_ok=True)
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(args.random_state)

    started = time.perf_counter()
    patients = pd.read_csv(args.data_dir / "patients.csv", dtype="string")
    category_maps = build_category_maps(patients)

    print("Loading encounter sequences and engineering features...", flush=True)
    train = load_split(args.data_dir, "train")
    test = load_split(args.data_dir, "test")
    if train.labels is None or test.labels is None:
        raise AssertionError("Train and test labels are required.")
    train_static = build_static_features(
        args.data_dir, "train", train.encounter_ids, patients, category_maps
    )
    test_static = build_static_features(
        args.data_dir, "test", test.encounter_ids, patients, category_maps
    )
    x_train = sequence_features(train.vitals, train_static)
    x_test = sequence_features(test.vitals, test_static)
    train_labels = train.labels.reshape(-1, ROWS_PER_ENCOUNTER)
    test_labels = test.labels.reshape(-1, ROWS_PER_ENCOUNTER)

    train_means, train_variances = feature_statistics(x_train)
    impute_non_finite(x_train, train_means)
    impute_non_finite(x_test, train_means)
    validation_model = make_temporal_model(
        train_means,
        train_variances,
        channels=args.channels,
    )
    print(
        f"Training {validation_model.count_params():,}-parameter temporal CNN "
        f"for at most {args.max_epochs} epochs...",
        flush=True,
    )
    validation_fit_started = time.perf_counter()
    history = validation_model.fit(
        x_train,
        train_labels,
        sample_weight=make_sample_weights(train_labels),
        validation_data=(x_test, test_labels),
        epochs=args.max_epochs,
        batch_size=args.batch_size,
        shuffle=True,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=2,
                min_delta=5e-4,
                restore_best_weights=True,
                verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=1,
                min_delta=5e-4,
                min_lr=1e-5,
                verbose=1,
            ),
        ],
        verbose=2,
    )
    validation_fit_seconds = time.perf_counter() - validation_fit_started
    history_values = history_as_json(history)
    best_epoch = int(np.argmin(history_values["val_loss"]) + 1)

    validation_probabilities_3d = validation_model.predict(
        x_test, batch_size=args.batch_size, verbose=1
    )
    validation_probabilities = validation_probabilities_3d.reshape(-1, 4)
    np.savez_compressed(
        args.outputs_dir / "tensorflow_validation_probabilities.npz",
        probabilities=validation_probabilities,
        labels=test.labels,
    )
    policy, policy_tuning = tune_prediction_policy(
        validation_probabilities,
        test.labels,
        len(test.encounter_ids),
        max_false_alarm_rate=args.max_false_alarm_rate,
        max_crisis_as_normal_rate=args.max_crisis_as_normal_rate,
    )
    policy_predictions, utility_actions = apply_prediction_policy(
        validation_probabilities, len(test.encounter_ids), policy
    )
    validation = validation_report(
        test.labels,
        validation_probabilities,
        policy_predictions,
        utility_actions,
        policy,
        policy_tuning,
    )
    print(
        "Validation: "
        f"accuracy={validation['raw_argmax']['accuracy']:.6f}, "
        f"false_alarms={policy_tuning['false_alarm_count']}, "
        f"crisis_as_normal={policy_tuning['crisis_as_normal_count']}, "
        f"reward={validation['documented_reward']['competition_policy']}",
        flush=True,
    )

    architecture = model_description(validation_model)
    del validation_model, validation_probabilities_3d, validation_probabilities
    del policy_predictions, utility_actions
    tf.keras.backend.clear_session()
    gc.collect()

    # Refit the chosen epoch count on every labelled encounter.
    combined_features = np.concatenate([x_train, x_test], axis=0)
    combined_labels = np.concatenate([train_labels, test_labels], axis=0)
    del x_train, x_test, train_labels, test_labels
    gc.collect()
    combined_means, combined_variances = feature_statistics(combined_features)
    impute_non_finite(combined_features, combined_means)
    final_model = make_temporal_model(
        combined_means,
        combined_variances,
        channels=args.channels,
    )
    print(
        f"Refitting on train + test for {best_epoch} selected epoch(s)...",
        flush=True,
    )
    final_fit_started = time.perf_counter()
    final_model.fit(
        combined_features,
        combined_labels,
        sample_weight=make_sample_weights(combined_labels),
        epochs=best_epoch,
        batch_size=args.batch_size,
        shuffle=True,
        verbose=2,
    )
    final_fit_seconds = time.perf_counter() - final_fit_started
    del combined_features, combined_labels
    gc.collect()

    print("Generating TensorFlow holdout predictions...", flush=True)
    holdout = load_split(args.data_dir, "holdout")
    holdout_static = build_static_features(
        args.data_dir,
        "holdout",
        holdout.encounter_ids,
        patients,
        category_maps,
    )
    holdout_features = sequence_features(holdout.vitals, holdout_static)
    impute_non_finite(holdout_features, combined_means)
    holdout_probabilities = final_model.predict(
        holdout_features, batch_size=args.batch_size, verbose=1
    ).reshape(-1, 4)
    np.savez_compressed(
        args.outputs_dir / "tensorflow_holdout_probabilities.npz",
        probabilities=holdout_probabilities,
    )
    predictions, _ = apply_prediction_policy(
        holdout_probabilities, len(holdout.encounter_ids), policy
    )
    if not set(np.unique(predictions)).issubset(CLASS_NAMES):
        raise ValueError("Generated an invalid prediction label.")

    sample = pd.read_csv(args.data_dir / "sample_submission.csv")
    if sample.columns.tolist() != ["ID", "predicted_label"]:
        raise ValueError("Unexpected sample submission columns.")
    if len(sample) != len(predictions):
        raise ValueError("Prediction count does not match sample submission.")
    submission = sample.copy()
    submission["predicted_label"] = predictions
    submission_path = args.outputs_dir / "submission_tensorflow.csv"
    submission.to_csv(submission_path, index=False)

    model_path = args.models_dir / "healthhack_tensorflow.keras"
    metadata_path = args.models_dir / "healthhack_tensorflow.joblib"
    final_model.save(model_path)

    metrics: dict[str, Any] = {
        "data": {
            "train_rows": int(len(train.labels)),
            "train_encounters": int(len(train.encounter_ids)),
            "train_label_distribution": label_distribution(train.labels),
            "validation_rows": int(len(test.labels)),
            "validation_encounters": int(len(test.encounter_ids)),
            "validation_label_distribution": label_distribution(test.labels),
        },
        "model": {
            **architecture,
            "channels": args.channels,
            "max_epochs": args.max_epochs,
            "best_epoch": best_epoch,
            "batch_size": args.batch_size,
            "class_weights": [1.2, 1.0, 1.5, 1.0],
            "loss": "cross_entropy_plus_documented_asymmetric_cost",
            "features": FEATURE_NAMES,
            "artifact_path": str(model_path),
            "metadata_path": str(metadata_path),
        },
        "training_history": history_values,
        "validation": validation,
        "holdout": {
            "rows": int(len(predictions)),
            "encounters": int(len(holdout.encounter_ids)),
            "prediction_distribution": label_distribution(predictions),
            "submission_path": str(submission_path),
        },
        "timing_seconds": {
            "validation_fit": validation_fit_seconds,
            "final_fit": final_fit_seconds,
            "total": time.perf_counter() - started,
        },
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
            "tensorflow": tf.__version__,
        },
    }
    artifact = {
        "schema_version": 1,
        "model_path": model_path.name,
        "prediction_policy": policy.to_dict(),
        "category_maps": category_maps,
        "feature_names": FEATURE_NAMES,
        "feature_fill_values": combined_means,
        "validation_metrics": validation,
    }
    joblib.dump(artifact, metadata_path, compress=3)
    metrics_path = args.outputs_dir / "tensorflow_validation_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
        file.write("\n")

    print(f"Saved model: {model_path}")
    print(f"Saved metadata: {metadata_path}")
    print(f"Saved predictions: {submission_path}")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
