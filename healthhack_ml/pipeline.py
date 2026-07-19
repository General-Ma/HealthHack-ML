"""Data loading, feature engineering, scoring, and prediction policy."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROWS_PER_ENCOUNTER = 720
VITAL_COLUMNS = [
    "heart_rate",
    "systolic_bp",
    "diastolic_bp",
    "respiratory_rate",
    "oxygen_saturation",
]
NUMERIC_PATIENT_COLUMNS = ["age", "bmi", "pain_score"]
CATEGORICAL_PATIENT_COLUMNS = [
    "gender",
    "race",
    "ethnicity",
    "marital_status",
    "state",
    "reason_for_visit",
]
CLASS_NAMES = {0: "normal", 1: "warning", 2: "crisis", 3: "dead"}

# The evaluation table supplied in AGENTS.md defines only these rows/actions.
# Label/action 3 is deliberately kept out rather than assigning an invented cost.
DOCUMENTED_REWARD = np.array(
    [
        [0, -2, -2],
        [-3, 2, -1],
        [-10, -3, 3],
    ],
    dtype=np.int16,
)

DYNAMIC_FEATURE_NAMES = (
    VITAL_COLUMNS
    + ["encounter_progress", "zero_vital_count"]
    + [f"{column}_from_baseline" for column in VITAL_COLUMNS]
    + [f"{column}_baseline_ratio" for column in VITAL_COLUMNS]
    + [f"{column}_from_5min_mean" for column in VITAL_COLUMNS]
    + [f"{column}_change_60sec" for column in VITAL_COLUMNS]
    + [f"{column}_baseline_zscore" for column in VITAL_COLUMNS]
    + [f"{column}_from_1min_mean" for column in VITAL_COLUMNS]
    + [f"{column}_5min_std" for column in VITAL_COLUMNS]
    + [f"{column}_centered_2min_from_baseline" for column in VITAL_COLUMNS]
    + [f"{column}_centered_5min_from_baseline" for column in VITAL_COLUMNS]
    + [f"{column}_change_5min" for column in VITAL_COLUMNS]
)

ECG_FEATURE_NAMES = [
    "ecg_hr_bpm",
    "ecg_mean",
    "ecg_std",
    "ecg_min",
    "ecg_max",
    "ecg_range",
    "ecg_q05",
    "ecg_q95",
    "ecg_diff_std",
]

FEATURE_NAMES = (
    DYNAMIC_FEATURE_NAMES
    + NUMERIC_PATIENT_COLUMNS
    + ECG_FEATURE_NAMES
    + CATEGORICAL_PATIENT_COLUMNS
)
CATEGORICAL_FEATURE_INDICES = list(
    range(
        len(DYNAMIC_FEATURE_NAMES)
        + len(NUMERIC_PATIENT_COLUMNS)
        + len(ECG_FEATURE_NAMES),
        len(FEATURE_NAMES),
    )
)


@dataclass(frozen=True)
class PredictionPolicy:
    """Validation-tuned, false-alarm-constrained decision policy."""

    alarm_smoothing_window: int = 1
    alarm_model_weight: float = 1.0
    alarm_probability_threshold: float = 0.5
    crisis_conditional_probability_threshold: float = 1.0 / 3.0
    dead_smoothing_window: int = 1
    dead_probability_threshold: float = 0.5
    dead_min_consecutive: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SplitData:
    """One split represented in encounter-major order."""

    encounter_ids: np.ndarray
    vitals: np.ndarray
    labels: np.ndarray | None


def load_split(data_dir: Path, split: str) -> SplitData:
    """Load a tabular split and verify its encounter layout."""

    columns = ["encounter_id", *VITAL_COLUMNS]
    if split != "holdout":
        columns.append("label")
    dtypes: dict[str, str] = {
        "encounter_id": "string",
        **{column: "float32" for column in VITAL_COLUMNS},
        "label": "int8",
    }
    frame = pd.read_csv(
        data_dir / f"{split}_data.csv",
        usecols=columns,
        dtype={column: dtypes[column] for column in columns},
    )
    if len(frame) % ROWS_PER_ENCOUNTER:
        raise ValueError(
            f"{split} has {len(frame)} rows, which is not divisible by "
            f"{ROWS_PER_ENCOUNTER}."
        )

    encounter_matrix = frame["encounter_id"].to_numpy().reshape(
        -1, ROWS_PER_ENCOUNTER
    )
    if not np.all(encounter_matrix == encounter_matrix[:, :1]):
        raise ValueError(f"{split} rows are not contiguous by encounter.")
    encounter_ids = encounter_matrix[:, 0].astype(str)
    if pd.Index(encounter_ids).nunique() != len(encounter_ids):
        raise ValueError(f"{split} contains duplicate encounter blocks.")

    vitals = frame[VITAL_COLUMNS].to_numpy(dtype=np.float32).reshape(
        -1, ROWS_PER_ENCOUNTER, len(VITAL_COLUMNS)
    )
    labels = None
    if split != "holdout":
        labels = frame["label"].to_numpy(dtype=np.int8)
        unknown = np.setdiff1d(np.unique(labels), np.array(list(CLASS_NAMES)))
        if len(unknown):
            raise ValueError(f"{split} contains unknown labels: {unknown.tolist()}")
    return SplitData(encounter_ids=encounter_ids, vitals=vitals, labels=labels)


def build_category_maps(patients: pd.DataFrame) -> dict[str, list[str]]:
    """Create stable encodings without using target labels."""

    return {
        column: sorted(patients[column].dropna().astype(str).unique().tolist())
        for column in CATEGORICAL_PATIENT_COLUMNS
    }


def _ecg_features(data_dir: Path, split: str, encounter_ids: np.ndarray) -> np.ndarray:
    archive = np.load(data_dir / f"{split}_ecg.npz", allow_pickle=False)
    archive_ids = archive["encounter_ids"].astype(str)
    if pd.Index(archive_ids).nunique() != len(archive_ids):
        raise ValueError(f"{split}_ecg.npz contains duplicate encounter IDs.")
    lookup = {encounter_id: index for index, encounter_id in enumerate(archive_ids)}
    try:
        order = np.array([lookup[encounter_id] for encounter_id in encounter_ids])
    except KeyError as error:
        raise ValueError(f"ECG is missing encounter {error.args[0]}") from error

    ecg = archive["ecg_data"][order].astype(np.float32)
    if not np.isfinite(ecg).all():
        raise ValueError(f"{split}_ecg.npz contains non-finite ECG values.")
    ecg_difference = np.diff(ecg, axis=1)
    return np.column_stack(
        [
            archive["hr_bpm"][order],
            ecg.mean(axis=1),
            ecg.std(axis=1),
            ecg.min(axis=1),
            ecg.max(axis=1),
            np.ptp(ecg, axis=1),
            np.quantile(ecg, 0.05, axis=1),
            np.quantile(ecg, 0.95, axis=1),
            ecg_difference.std(axis=1),
        ]
    ).astype(np.float32)


def build_static_features(
    data_dir: Path,
    split: str,
    encounter_ids: np.ndarray,
    patients: pd.DataFrame,
    category_maps: dict[str, list[str]],
) -> np.ndarray:
    """Join numeric patient fields, compact categories, and ECG summaries."""

    indexed = patients.set_index("encounter_id", drop=False)
    missing = pd.Index(encounter_ids).difference(indexed.index.astype(str))
    if len(missing):
        raise ValueError(f"patients.csv is missing {len(missing)} {split} encounters.")
    selected = indexed.reindex(encounter_ids)

    numeric = selected[NUMERIC_PATIENT_COLUMNS].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=np.float32)
    categorical = np.column_stack(
        [
            pd.Categorical(
                selected[column], categories=category_maps[column]
            ).codes.astype(np.float32)
            for column in CATEGORICAL_PATIENT_COLUMNS
        ]
    )
    ecg = _ecg_features(data_dir, split, encounter_ids)
    return np.column_stack([numeric, ecg, categorical]).astype(np.float32)


def _trailing_stats(
    values: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray]:
    encounters, timesteps, dimensions = values.shape
    cumulative = np.concatenate(
        [
            np.zeros((encounters, 1, dimensions), dtype=np.float32),
            np.cumsum(values, axis=1, dtype=np.float32),
        ],
        axis=1,
    )
    cumulative_squared = np.concatenate(
        [
            np.zeros((encounters, 1, dimensions), dtype=np.float32),
            np.cumsum(values * values, axis=1, dtype=np.float32),
        ],
        axis=1,
    )
    ends = np.arange(1, timesteps + 1)
    starts = np.maximum(ends - window, 0)
    counts = (ends - starts).astype(np.float32)[None, :, None]
    mean = (cumulative[:, ends] - cumulative[:, starts]) / counts
    variance = np.maximum(
        (cumulative_squared[:, ends] - cumulative_squared[:, starts]) / counts
        - mean * mean,
        0,
    )
    return mean, np.sqrt(variance, out=variance)


def _centered_mean(values: np.ndarray, window: int) -> np.ndarray:
    encounters, timesteps, dimensions = values.shape
    cumulative = np.concatenate(
        [
            np.zeros((encounters, 1, dimensions), dtype=np.float32),
            np.cumsum(values, axis=1, dtype=np.float32),
        ],
        axis=1,
    )
    positions = np.arange(timesteps)
    left = (window - 1) // 2
    right = window // 2
    starts = np.maximum(positions - left, 0)
    ends = np.minimum(positions + right + 1, timesteps)
    counts = (ends - starts).astype(np.float32)[None, :, None]
    return (cumulative[:, ends] - cumulative[:, starts]) / counts


def build_features(vitals: np.ndarray, static: np.ndarray) -> np.ndarray:
    """Build patient-relative, persistence, context, patient, and ECG features."""

    encounters, timesteps, _ = vitals.shape
    if timesteps != ROWS_PER_ENCOUNTER:
        raise ValueError(f"Expected {ROWS_PER_ENCOUNTER} rows per encounter.")
    progress = np.broadcast_to(
        np.arange(timesteps, dtype=np.float32)[None, :, None]
        / (timesteps - 1),
        (encounters, timesteps, 1),
    )
    zero_count = (vitals == 0).sum(axis=2, keepdims=True).astype(np.float32)

    # The first two minutes are overwhelmingly normal in the audited training data.
    baseline = vitals[:, :24].mean(axis=1, keepdims=True)
    baseline_std = vitals[:, :24].std(axis=1, keepdims=True)
    mean_1min, _ = _trailing_stats(vitals, window=12)
    mean_5min, std_5min = _trailing_stats(vitals, window=60)
    centered_2min = _centered_mean(vitals, window=25)
    centered_5min = _centered_mean(vitals, window=61)
    lag_1min = np.maximum(np.arange(timesteps) - 12, 0)
    lag_5min = np.maximum(np.arange(timesteps) - 60, 0)
    dynamic = np.concatenate(
        [
            vitals,
            progress,
            zero_count,
            vitals - baseline,
            vitals / np.maximum(baseline, 1),
            vitals - mean_5min,
            vitals - vitals[:, lag_1min],
            (vitals - baseline) / np.maximum(baseline_std, 1),
            vitals - mean_1min,
            std_5min,
            centered_2min - baseline,
            centered_5min - baseline,
            vitals - vitals[:, lag_5min],
        ],
        axis=2,
        dtype=np.float32,
    )
    expanded_static = np.broadcast_to(
        static[:, None, :],
        (encounters, timesteps, static.shape[1]),
    )
    features = np.concatenate(
        [dynamic, expanded_static], axis=2, dtype=np.float32
    ).reshape(encounters * timesteps, -1)
    if features.shape[1] != len(FEATURE_NAMES):
        raise AssertionError(
            f"Built {features.shape[1]} features; expected {len(FEATURE_NAMES)}."
        )
    return features


def centered_probability_mean(
    probabilities: np.ndarray, encounter_count: int, window: int
) -> np.ndarray:
    """Average local probabilities without crossing encounter boundaries."""

    values = probabilities.reshape(encounter_count, ROWS_PER_ENCOUNTER, -1)
    if window <= 1:
        return values.copy()
    left = (window - 1) // 2
    right = window // 2
    cumulative = np.concatenate(
        [
            np.zeros((encounter_count, 1, values.shape[2]), dtype=np.float64),
            np.cumsum(values, axis=1, dtype=np.float64),
        ],
        axis=1,
    )
    positions = np.arange(ROWS_PER_ENCOUNTER)
    starts = np.maximum(positions - left, 0)
    ends = np.minimum(positions + right + 1, ROWS_PER_ENCOUNTER)
    counts = (ends - starts)[None, :, None]
    return (cumulative[:, ends] - cumulative[:, starts]) / counts


def utility_actions(
    probabilities: np.ndarray,
    warning_scale: float,
    crisis_scale: float,
) -> np.ndarray:
    """Choose the action with maximum documented expected reward."""

    adjusted = probabilities[..., :3].copy()
    adjusted[..., 1] *= warning_scale
    adjusted[..., 2] *= crisis_scale
    expected = adjusted @ DOCUMENTED_REWARD
    return expected.argmax(axis=-1).astype(np.int8)


def sequence_utility_actions(
    probabilities: np.ndarray,
    warning_scale: float,
    crisis_scale: float,
    transition_penalty: float,
) -> np.ndarray:
    """Decode utility actions while penalising short-lived alarm transitions."""

    adjusted = probabilities[..., :3].copy()
    adjusted[..., 1] *= warning_scale
    adjusted[..., 2] *= crisis_scale
    adjusted /= np.maximum(adjusted.sum(axis=-1, keepdims=True), 1e-12)
    local_reward = adjusted @ DOCUMENTED_REWARD
    if transition_penalty <= 0:
        return local_reward.argmax(axis=-1).astype(np.int8)

    encounters, timesteps, state_count = local_reward.shape
    transition_reward = np.full(
        (state_count, state_count), -transition_penalty, dtype=np.float64
    )
    np.fill_diagonal(transition_reward, 0)
    cumulative_reward = local_reward[:, 0].copy()
    back_pointer = np.empty(
        (encounters, timesteps, state_count), dtype=np.int8
    )
    back_pointer[:, 0] = 0
    for timestep in range(1, timesteps):
        candidates = cumulative_reward[:, :, None] + transition_reward[None]
        back_pointer[:, timestep] = candidates.argmax(axis=1)
        cumulative_reward = local_reward[:, timestep] + candidates.max(axis=1)

    actions = np.empty((encounters, timesteps), dtype=np.int8)
    actions[:, -1] = cumulative_reward.argmax(axis=1)
    encounter_indices = np.arange(encounters)
    for timestep in range(timesteps - 1, 0, -1):
        actions[:, timestep - 1] = back_pointer[
            encounter_indices, timestep, actions[:, timestep]
        ]
    return actions


def documented_reward_score(y_true: np.ndarray, actions: np.ndarray) -> int:
    """Score rows whose true labels and actions are covered by the supplied table."""

    y_true = np.asarray(y_true)
    actions = np.asarray(actions)
    if np.any((y_true < 0) | (y_true > 2)):
        raise ValueError("Documented reward is defined only for true labels 0, 1, 2.")
    if np.any((actions < 0) | (actions > 2)):
        raise ValueError("Documented reward is defined only for actions 0, 1, 2.")
    return int(DOCUMENTED_REWARD[y_true, actions].sum())


def _persistent_detection(signal: np.ndarray, minimum_run: int) -> np.ndarray:
    """Make an absorbing state active after its first sustained detection."""

    encounters, timesteps = signal.shape
    if minimum_run <= 1:
        confirmed_start = signal
    else:
        cumulative = np.concatenate(
            [
                np.zeros((encounters, 1), dtype=np.int32),
                np.cumsum(signal, axis=1, dtype=np.int32),
            ],
            axis=1,
        )
        ends = np.arange(minimum_run, timesteps + 1)
        run_sum = cumulative[:, ends] - cumulative[:, ends - minimum_run]
        confirmed_start = np.zeros_like(signal)
        confirmed_start[:, ends - minimum_run] = run_sum == minimum_run
    return np.maximum.accumulate(confirmed_start, axis=1).astype(bool)


def tune_prediction_policy(
    probabilities: np.ndarray,
    alarm_probabilities: np.ndarray,
    y_true: np.ndarray,
    encounter_count: int,
    max_false_alarm_rate: float = 0.01,
) -> tuple[PredictionPolicy, dict[str, float | int]]:
    """Maximise reward subject to a strict, auditable false-alarm ceiling."""

    if not 0 < max_false_alarm_rate <= 0.1:
        raise ValueError("max_false_alarm_rate must be in (0, 0.1].")
    if alarm_probabilities.shape != (len(y_true),):
        raise ValueError("Alarm probabilities do not match the labelled rows.")

    labels = y_true.reshape(encounter_count, ROWS_PER_ENCOUNTER)
    documented_mask = labels < 3
    normal_count = int((labels == 0).sum())
    crisis_count = int((labels == 2).sum())
    alternating_half = np.arange(encounter_count) % 2 == 0
    half_normal_counts = (
        int((labels[alternating_half] == 0).sum()),
        int((labels[~alternating_half] == 0).sum()),
    )
    # The secondary half-sample ceiling guards against selecting a threshold that
    # happens to satisfy the aggregate limit due to a few easy encounters.
    half_false_alarm_ceiling = max_false_alarm_rate + 0.0025
    smoothing_grid = (21, 25, 29, 33, 37)
    alarm_model_weight_grid = (0.5, 0.65, 0.75, 0.85, 1.0)
    alarm_threshold_grid = np.arange(0.4, 0.951, 0.01)
    crisis_threshold_grid = (0.15, 0.175, 0.2, 0.225)

    utility_candidates: list[
        tuple[int, int, int, int, float, float, float, float, float, int]
    ] = []
    for window in smoothing_grid:
        smoothed = centered_probability_mean(
            probabilities, encounter_count, window
        )
        multiclass_alarm_probability = smoothed[..., 1:3].sum(axis=2)
        alarm_gate_probability = centered_probability_mean(
            np.column_stack([1.0 - alarm_probabilities, alarm_probabilities]),
            encounter_count,
            window,
        )[..., 1]
        crisis_share = smoothed[..., 2] / np.maximum(
            multiclass_alarm_probability, 1e-12
        )
        for alarm_model_weight in alarm_model_weight_grid:
            alarm_probability = (
                alarm_model_weight * alarm_gate_probability
                + (1.0 - alarm_model_weight) * multiclass_alarm_probability
            )
            for alarm_threshold in alarm_threshold_grid:
                alarm = alarm_probability >= alarm_threshold
                for crisis_threshold in crisis_threshold_grid:
                    actions = np.where(
                        alarm,
                        np.where(crisis_share >= crisis_threshold, 2, 1),
                        0,
                    ).astype(np.int8)
                    score = documented_reward_score(
                        labels[documented_mask], actions[documented_mask]
                    )
                    false_alarms = int(((labels == 0) & (actions != 0)).sum())
                    crisis_as_normal = int(
                        ((labels == 2) & (actions == 0)).sum()
                    )
                    even_false_alarm_rate = float(
                        (
                            (labels[alternating_half] == 0)
                            & (actions[alternating_half] != 0)
                        ).sum()
                        / half_normal_counts[0]
                    )
                    odd_false_alarm_rate = float(
                        (
                            (labels[~alternating_half] == 0)
                            & (actions[~alternating_half] != 0)
                        ).sum()
                        / half_normal_counts[1]
                    )
                    utility_candidates.append(
                        (
                            score,
                            false_alarms,
                            crisis_as_normal,
                            window,
                            alarm_model_weight,
                            float(alarm_threshold),
                            crisis_threshold,
                            even_false_alarm_rate,
                            odd_false_alarm_rate,
                            int((actions[:, 1:] != actions[:, :-1]).sum()),
                        )
                    )
    feasible_candidates = [
        candidate
        for candidate in utility_candidates
        if candidate[1] / normal_count <= max_false_alarm_rate
        and max(candidate[7], candidate[8]) <= half_false_alarm_ceiling
    ]
    false_alarm_constrained = [
        candidate
        for candidate in utility_candidates
        if candidate[1] / normal_count <= max_false_alarm_rate
    ]
    if not false_alarm_constrained:
        minimum_rate = (
            min(candidate[1] for candidate in utility_candidates) / normal_count
        )
        raise RuntimeError(
            "No policy satisfies the requested false-alarm ceiling; "
            f"lowest candidate rate is {minimum_rate:.6f}."
        )
    candidate_pool = feasible_candidates or false_alarm_constrained
    best_utility = max(candidate_pool, key=lambda candidate: candidate[0])

    dead_truth = labels == 3
    threshold_grid = np.arange(0.35, 0.976, 0.025)
    run_grid = (1, 3, 5, 9, 13)
    dead_smoothing_grid = (1, 5, 9, 13, 17, 25)
    best_dead: tuple[float, float, int, int, float, int] | None = None
    for window in dead_smoothing_grid:
        dead_probability = centered_probability_mean(
            probabilities, encounter_count, window
        )[..., 3]
        for threshold in threshold_grid:
            signal = dead_probability >= threshold
            for minimum_run in run_grid:
                prediction = _persistent_detection(signal, minimum_run)
                score = f1_score(dead_truth.ravel(), prediction.ravel())
                recall = float((prediction & dead_truth).sum() / dead_truth.sum())
                false_positives = int((prediction & ~dead_truth).sum())
                candidate = (
                    float(score),
                    recall,
                    -false_positives,
                    window,
                    float(threshold),
                    minimum_run,
                )
                if best_dead is None or candidate[:3] > best_dead[:3]:
                    best_dead = candidate
    assert best_dead is not None

    policy = PredictionPolicy(
        alarm_smoothing_window=best_utility[3],
        alarm_model_weight=best_utility[4],
        alarm_probability_threshold=best_utility[5],
        crisis_conditional_probability_threshold=best_utility[6],
        dead_smoothing_window=best_dead[3],
        dead_probability_threshold=best_dead[4],
        dead_min_consecutive=best_dead[5],
    )
    tuning_metrics: dict[str, float | int] = {
        "documented_reward": best_utility[0],
        "false_alarm_count": best_utility[1],
        "false_alarm_rate": best_utility[1] / normal_count,
        "max_false_alarm_rate": max_false_alarm_rate,
        "even_encounter_false_alarm_rate": best_utility[7],
        "odd_encounter_false_alarm_rate": best_utility[8],
        "half_false_alarm_ceiling": half_false_alarm_ceiling,
        "crisis_as_normal_count": best_utility[2],
        "crisis_as_normal_rate": best_utility[2] / crisis_count,
        "action_transition_count": best_utility[9],
        "dead_f1": best_dead[0],
        "dead_recall": best_dead[1],
        "dead_false_positive_count": -best_dead[2],
    }
    return policy, tuning_metrics


def apply_prediction_policy(
    probabilities: np.ndarray,
    encounter_count: int,
    policy: PredictionPolicy,
    alarm_probabilities: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Gate alarms conservatively, then assign severity and absorbing death."""

    smoothed = centered_probability_mean(
        probabilities, encounter_count, policy.alarm_smoothing_window
    )
    multiclass_alarm_probability = smoothed[..., 1:3].sum(axis=2)
    if alarm_probabilities is None:
        alarm_gate_probability = multiclass_alarm_probability
    else:
        if alarm_probabilities.shape != (len(probabilities),):
            raise ValueError("Alarm probabilities do not match multiclass rows.")
        alarm_gate_probability = centered_probability_mean(
            np.column_stack([1.0 - alarm_probabilities, alarm_probabilities]),
            encounter_count,
            policy.alarm_smoothing_window,
        )[..., 1]
    alarm_probability = (
        policy.alarm_model_weight * alarm_gate_probability
        + (1.0 - policy.alarm_model_weight) * multiclass_alarm_probability
    )
    crisis_share = smoothed[..., 2] / np.maximum(
        multiclass_alarm_probability, 1e-12
    )
    alarm = alarm_probability >= policy.alarm_probability_threshold
    actions = np.where(
        alarm,
        np.where(
            crisis_share >= policy.crisis_conditional_probability_threshold,
            2,
            1,
        ),
        0,
    )

    dead_probability = centered_probability_mean(
        probabilities, encounter_count, policy.dead_smoothing_window
    )[..., 3]
    dead_signal = dead_probability >= policy.dead_probability_threshold
    dead_mask = _persistent_detection(dead_signal, policy.dead_min_consecutive)
    predictions = actions.copy()
    predictions[dead_mask] = 3
    return predictions.ravel().astype(np.int8), actions.ravel().astype(np.int8)
