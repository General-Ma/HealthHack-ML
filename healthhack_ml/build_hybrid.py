"""Validate and persist the selected LightGBM/TensorFlow probability blend."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    recall_score,
)

from .hybrid import blend_probabilities
from .pipeline import (
    CLASS_NAMES,
    FEATURE_NAMES,
    ROWS_PER_ENCOUNTER,
    apply_prediction_policy,
    documented_reward_score,
    tune_prediction_policy,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lightgbm-probabilities",
        type=Path,
        default=Path("outputs/lgbm_validation_probabilities.npz"),
    )
    parser.add_argument(
        "--tensorflow-probabilities",
        type=Path,
        default=Path("outputs/tensorflow_validation_probabilities.npz"),
    )
    parser.add_argument("--tensorflow-weight", type=float, default=0.3)
    parser.add_argument("--max-false-alarm-rate", type=float, default=0.04)
    parser.add_argument("--max-crisis-as-normal-rate", type=float, default=0.003)
    parser.add_argument(
        "--artifact", type=Path, default=Path("models/healthhack_hybrid.joblib")
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("outputs/hybrid_validation_metrics.json"),
    )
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


def main() -> None:
    args = parse_args()
    lightgbm = np.load(args.lightgbm_probabilities)
    tensorflow = np.load(args.tensorflow_probabilities)
    labels = lightgbm["labels"]
    if not np.array_equal(labels, tensorflow["labels"]):
        raise ValueError("Component validation labels do not match exactly.")
    if len(labels) % ROWS_PER_ENCOUNTER:
        raise ValueError("Validation rows are not complete encounter sequences.")
    probabilities = blend_probabilities(
        lightgbm["probabilities"],
        tensorflow["probabilities"],
        args.tensorflow_weight,
    )
    encounter_count = len(labels) // ROWS_PER_ENCOUNTER
    policy, policy_tuning = tune_prediction_policy(
        probabilities,
        labels,
        encounter_count,
        max_false_alarm_rate=args.max_false_alarm_rate,
        max_crisis_as_normal_rate=args.max_crisis_as_normal_rate,
    )
    predictions, utility_actions = apply_prediction_policy(
        probabilities, encounter_count, policy
    )
    raw_predictions = probabilities.argmax(axis=1).astype(np.int8)
    documented_mask = labels < 3
    documented_labels = labels[documented_mask]

    metrics: dict[str, Any] = {
        "model": {
            "type": "probability_blend",
            "lightgbm_weight": 1 - args.tensorflow_weight,
            "tensorflow_weight": args.tensorflow_weight,
            "lightgbm_artifact": "models/healthhack_lgbm.joblib",
            "tensorflow_artifact": "models/healthhack_tensorflow.keras",
            "feature_count": len(FEATURE_NAMES),
        },
        "data": {
            "validation_rows": int(len(labels)),
            "validation_encounters": encounter_count,
            "validation_label_distribution": {
                CLASS_NAMES[int(value)]: int(count)
                for value, count in zip(*np.unique(labels, return_counts=True))
            },
        },
        "validation": {
            "raw_argmax": classification_metrics(
                labels, raw_predictions, probabilities
            ),
            "competition_policy": classification_metrics(labels, predictions),
            "prediction_policy": policy.to_dict(),
            "policy_tuning": policy_tuning,
            "documented_reward": {
                "scope": (
                    "True labels/actions 0-2 only; no cost was invented for label 3."
                ),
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
        },
        "selection": {
            "candidate_tensorflow_weights": [0.2, 0.3, 0.4, 0.5],
            "criterion": (
                "Maximum documented reward subject to false-alarm and "
                "crisis-as-normal constraints."
            ),
        },
        "versions": {
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }
    artifact = {
        "schema_version": 1,
        "tensorflow_weight": args.tensorflow_weight,
        "lightgbm_model_path": "healthhack_lgbm.joblib",
        "tensorflow_metadata_path": "healthhack_tensorflow.joblib",
        "prediction_policy": policy.to_dict(),
        "feature_names": FEATURE_NAMES,
        "validation_metrics": metrics["validation"],
    }
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.artifact, compress=3)
    with args.metrics.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
        file.write("\n")
    print(
        "Hybrid validation: "
        f"accuracy={metrics['validation']['raw_argmax']['accuracy']:.6f}, "
        f"false_alarms={policy_tuning['false_alarm_count']}, "
        f"crisis_as_normal={policy_tuning['crisis_as_normal_count']}, "
        "reward="
        f"{metrics['validation']['documented_reward']['competition_policy']}"
    )
    print(f"Saved hybrid artifact: {args.artifact}")
    print(f"Saved hybrid metrics: {args.metrics}")


if __name__ == "__main__":
    main()
