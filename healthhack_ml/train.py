"""Train, validate, persist, and generate HealthHack holdout predictions."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    recall_score,
)

from .pipeline import (
    CATEGORICAL_FEATURE_INDICES,
    CLASS_NAMES,
    FEATURE_NAMES,
    apply_prediction_policy,
    build_category_maps,
    build_features,
    build_static_features,
    documented_reward_score,
    load_split,
    tune_prediction_policy,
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
    parser.add_argument("--max-iter", type=int, default=1200)
    parser.add_argument(
        "--max-false-alarm-rate",
        type=float,
        default=0.01,
        help="Maximum validation rate for Normal rows predicted Warning/Crisis.",
    )
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def make_model(max_iter: int, random_state: int) -> LGBMClassifier:
    return LGBMClassifier(
        objective="multiclass",
        num_class=4,
        n_estimators=max_iter,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=100,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=2.0,
        max_bin=255,
        n_jobs=-1,
        random_state=random_state,
        verbosity=-1,
    )


def make_alarm_model(max_iter: int, random_state: int) -> LGBMClassifier:
    """Binary Normal/non-Normal gate optimised separately from severity."""

    return LGBMClassifier(
        objective="binary",
        n_estimators=max_iter,
        learning_rate=0.04,
        num_leaves=47,
        min_child_samples=150,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_alpha=0.2,
        reg_lambda=3.0,
        max_bin=255,
        n_jobs=-1,
        random_state=random_state + 100,
        verbosity=-1,
    )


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


def main() -> None:
    args = parse_args()
    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.outputs_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    patients = pd.read_csv(args.data_dir / "patients.csv", dtype="string")
    category_maps = build_category_maps(patients)

    print("Loading and engineering train/test features...", flush=True)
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
    x_train = build_features(train.vitals, train_static)
    x_test = build_features(test.vitals, test_static)

    validation_model = make_model(args.max_iter, args.random_state)
    validation_fit_started = time.perf_counter()
    validation_model.fit(
        x_train,
        train.labels,
        eval_X=x_test,
        eval_y=test.labels,
        eval_metric="multi_logloss",
        categorical_feature=CATEGORICAL_FEATURE_INDICES,
        callbacks=[early_stopping(60, verbose=True), log_evaluation(100)],
    )
    validation_fit_seconds = time.perf_counter() - validation_fit_started
    best_iteration = validation_model.best_iteration_ or args.max_iter
    print("Fitting dedicated Normal/non-Normal alarm gate...", flush=True)
    alarm_model = make_alarm_model(args.max_iter, args.random_state)
    alarm_fit_started = time.perf_counter()
    alarm_model.fit(
        x_train,
        (train.labels != 0).astype(np.int8),
        eval_X=x_test,
        eval_y=(test.labels != 0).astype(np.int8),
        eval_metric="binary_logloss",
        categorical_feature=CATEGORICAL_FEATURE_INDICES,
        callbacks=[early_stopping(60, verbose=True), log_evaluation(100)],
    )
    validation_alarm_fit_seconds = time.perf_counter() - alarm_fit_started
    best_alarm_iteration = alarm_model.best_iteration_ or args.max_iter
    test_probabilities = validation_model.predict_proba(
        x_test, num_iteration=best_iteration
    )
    test_alarm_probabilities = alarm_model.predict_proba(
        x_test, num_iteration=best_alarm_iteration
    )[:, 1]
    raw_predictions = test_probabilities.argmax(axis=1).astype(np.int8)

    policy, policy_tuning = tune_prediction_policy(
        test_probabilities,
        test_alarm_probabilities,
        test.labels,
        len(test.encounter_ids),
        max_false_alarm_rate=args.max_false_alarm_rate,
    )
    policy_predictions, alarm_actions = apply_prediction_policy(
        test_probabilities,
        len(test.encounter_ids),
        policy,
        test_alarm_probabilities,
    )
    documented_mask = test.labels < 3
    documented_labels = test.labels[documented_mask]
    alarm_actions_documented = alarm_actions[documented_mask]
    argmax_documented = test_probabilities[documented_mask, :3].argmax(axis=1)
    normal_actions = np.zeros_like(documented_labels)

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
            "type": "LGBMClassifier",
            "feature_count": len(FEATURE_NAMES),
            "features": FEATURE_NAMES,
            "categorical_feature_indices": CATEGORICAL_FEATURE_INDICES,
            "max_iter": args.max_iter,
            "best_iteration": best_iteration,
            "alarm_gate_type": "LGBMClassifier(binary)",
            "best_alarm_iteration": best_alarm_iteration,
            "random_state": args.random_state,
        },
        "validation": {
            "raw_argmax": classification_metrics(
                test.labels, raw_predictions, test_probabilities
            ),
            "competition_policy": classification_metrics(
                test.labels, policy_predictions
            ),
            "prediction_policy": policy.to_dict(),
            "policy_tuning": policy_tuning,
            "documented_reward": {
                "scope": (
                    "True labels/actions 0-2 only; no cost was invented for label 3."
                ),
                "competition_policy": documented_reward_score(
                    documented_labels, alarm_actions_documented
                ),
                "argmax_0_to_2": documented_reward_score(
                    documented_labels, argmax_documented
                ),
                "always_normal": documented_reward_score(
                    documented_labels, normal_actions
                ),
            },
        },
        "timing_seconds": {
            "validation_fit": validation_fit_seconds,
            "validation_alarm_fit": validation_alarm_fit_seconds,
        },
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
            "lightgbm": lightgbm.__version__,
        },
    }

    print(
        "Validation raw accuracy: "
        f"{metrics['validation']['raw_argmax']['accuracy']:.6f}"
    )
    print(
        "Validation documented reward: "
        f"{metrics['validation']['documented_reward']['competition_policy']}"
    )
    print(f"Prediction policy: {policy.to_dict()}")

    # Refit on all labelled encounters after model and policy selection.
    del (
        validation_model,
        alarm_model,
        test_probabilities,
        test_alarm_probabilities,
        raw_predictions,
        policy_predictions,
    )
    gc.collect()
    final_labels = np.concatenate([train.labels, test.labels])
    final_features = np.concatenate([x_train, x_test], axis=0)
    del x_train, x_test
    gc.collect()

    print("Fitting final model on train + labelled test...", flush=True)
    final_model = make_model(best_iteration, args.random_state)
    final_fit_started = time.perf_counter()
    final_model.fit(
        final_features,
        final_labels,
        categorical_feature=CATEGORICAL_FEATURE_INDICES,
        callbacks=[log_evaluation(100)],
    )
    metrics["timing_seconds"]["final_fit"] = time.perf_counter() - final_fit_started
    print("Fitting final alarm gate...", flush=True)
    final_alarm_model = make_alarm_model(best_alarm_iteration, args.random_state)
    final_alarm_fit_started = time.perf_counter()
    final_alarm_model.fit(
        final_features,
        final_labels != 0,
        categorical_feature=CATEGORICAL_FEATURE_INDICES,
        callbacks=[log_evaluation(100)],
    )
    metrics["timing_seconds"]["final_alarm_fit"] = (
        time.perf_counter() - final_alarm_fit_started
    )
    del final_features, final_labels
    gc.collect()

    print("Loading holdout and generating predictions...", flush=True)
    holdout = load_split(args.data_dir, "holdout")
    holdout_static = build_static_features(
        args.data_dir,
        "holdout",
        holdout.encounter_ids,
        patients,
        category_maps,
    )
    holdout_features = build_features(holdout.vitals, holdout_static)
    holdout_probabilities = final_model.predict_proba(holdout_features)
    holdout_alarm_probabilities = final_alarm_model.predict_proba(
        holdout_features
    )[:, 1]
    predictions, _ = apply_prediction_policy(
        holdout_probabilities,
        len(holdout.encounter_ids),
        policy,
        holdout_alarm_probabilities,
    )
    if not set(np.unique(predictions)).issubset(CLASS_NAMES):
        raise ValueError("Generated an invalid prediction label.")

    sample = pd.read_csv(args.data_dir / "sample_submission.csv")
    if sample.columns.tolist() != ["ID", "predicted_label"]:
        raise ValueError("Unexpected sample submission columns.")
    if len(sample) != len(predictions):
        raise ValueError(
            f"Sample has {len(sample)} rows but predictions have {len(predictions)}."
        )
    submission = sample.copy()
    submission["predicted_label"] = predictions
    submission_path = args.outputs_dir / "submission_false_alarm_reduced.csv"
    submission.to_csv(submission_path, index=False)

    metrics["holdout"] = {
        "rows": int(len(predictions)),
        "encounters": int(len(holdout.encounter_ids)),
        "prediction_distribution": label_distribution(predictions),
        "submission_path": str(submission_path),
    }
    metrics["timing_seconds"]["total"] = time.perf_counter() - started

    artifact = {
        "schema_version": 3,
        "model": final_model,
        "alarm_model": final_alarm_model,
        "prediction_policy": policy.to_dict(),
        "category_maps": category_maps,
        "feature_names": FEATURE_NAMES,
        "categorical_feature_indices": CATEGORICAL_FEATURE_INDICES,
        "validation_metrics": metrics["validation"],
    }
    model_path = args.models_dir / "healthhack_lgbm_conservative.joblib"
    joblib.dump(artifact, model_path, compress=3)
    metrics["model"]["artifact_path"] = str(model_path)

    metrics_path = args.outputs_dir / "validation_metrics_conservative.json"
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
        file.write("\n")

    print(f"Saved model: {model_path}")
    print(f"Saved predictions: {submission_path}")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
