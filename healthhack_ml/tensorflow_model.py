"""Compact temporal TensorFlow model and sequence preprocessing helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import tensorflow as tf

from .pipeline import FEATURE_NAMES, ROWS_PER_ENCOUNTER, build_features


@tf.keras.utils.register_keras_serializable(package="healthhack_ml")
class AsymmetricSparseCrossentropy(tf.keras.losses.Loss):
    """Cross-entropy plus the documented cost of probability on bad actions."""

    def __init__(self, utility_weight: float = 1.0, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.utility_weight = utility_weight
        # Each documented reward row is shifted by its best possible reward and
        # normalised. Label/action 3 is left to cross-entropy because no reward
        # for it was supplied.
        self.utility_cost = tf.constant(
            [
                [0.0, 2.0 / 13.0, 2.0 / 13.0, 0.0],
                [5.0 / 13.0, 0.0, 3.0 / 13.0, 0.0],
                [1.0, 6.0 / 13.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
            dtype=tf.float32,
        )

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        labels = tf.cast(y_true, tf.int32)
        crossentropy = tf.keras.losses.sparse_categorical_crossentropy(
            labels, y_pred
        )
        row_cost = tf.gather(self.utility_cost, labels)
        expected_cost = tf.reduce_sum(y_pred * row_cost, axis=-1)
        return crossentropy + self.utility_weight * expected_cost

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "utility_weight": self.utility_weight}


def sequence_features(vitals: np.ndarray, static: np.ndarray) -> np.ndarray:
    """Return engineered features in encounter, time, feature order."""

    flat = build_features(vitals, static)
    return flat.reshape(-1, ROWS_PER_ENCOUNTER, len(FEATURE_NAMES))


def feature_statistics(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute train-only imputation means and normalisation variances."""

    means = np.nanmean(features, axis=(0, 1), dtype=np.float64).astype(np.float32)
    variances = np.nanvar(features, axis=(0, 1), dtype=np.float64).astype(np.float32)
    means = np.nan_to_num(means, nan=0.0, posinf=0.0, neginf=0.0)
    variances = np.nan_to_num(variances, nan=1.0, posinf=1.0, neginf=1.0)
    variances = np.maximum(variances, np.float32(1e-6))
    return means, variances


def impute_non_finite(features: np.ndarray, fill_values: np.ndarray) -> None:
    """Replace non-finite values in place using train-derived feature means."""

    invalid = ~np.isfinite(features)
    if invalid.any():
        _, _, feature_indices = np.nonzero(invalid)
        features[invalid] = fill_values[feature_indices]


def make_temporal_model(
    feature_means: np.ndarray,
    feature_variances: np.ndarray,
    *,
    channels: int = 40,
    dropout: float = 0.06,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """Build a small residual dilated CNN with a five-minute receptive field."""

    inputs = tf.keras.Input(
        shape=(ROWS_PER_ENCOUNTER, len(FEATURE_NAMES)),
        name="engineered_features",
    )
    normalised = tf.keras.layers.Normalization(
        axis=-1,
        mean=feature_means,
        variance=feature_variances,
        name="train_normalisation",
    )(inputs)
    hidden = tf.keras.layers.Conv1D(
        channels,
        kernel_size=1,
        use_bias=False,
        name="feature_projection",
    )(normalised)
    hidden = tf.keras.layers.LayerNormalization(name="projection_norm")(hidden)
    hidden = tf.keras.layers.Activation("swish", name="projection_activation")(hidden)

    for dilation in (1, 2, 4, 8, 16, 32):
        residual = hidden
        block = tf.keras.layers.SeparableConv1D(
            channels,
            kernel_size=5,
            padding="same",
            dilation_rate=dilation,
            use_bias=False,
            name=f"temporal_d{dilation}",
        )(hidden)
        block = tf.keras.layers.LayerNormalization(
            name=f"temporal_d{dilation}_norm"
        )(block)
        block = tf.keras.layers.Activation(
            "swish", name=f"temporal_d{dilation}_activation"
        )(block)
        block = tf.keras.layers.SpatialDropout1D(
            dropout, name=f"temporal_d{dilation}_dropout"
        )(block)
        block = tf.keras.layers.Conv1D(
            channels,
            kernel_size=1,
            use_bias=False,
            name=f"temporal_d{dilation}_mix",
        )(block)
        block = tf.keras.layers.LayerNormalization(
            name=f"temporal_d{dilation}_mix_norm"
        )(block)
        hidden = tf.keras.layers.Add(name=f"temporal_d{dilation}_residual")(
            [residual, block]
        )
        hidden = tf.keras.layers.Activation(
            "swish", name=f"temporal_d{dilation}_output"
        )(hidden)

    probabilities = tf.keras.layers.Dense(
        4,
        activation="softmax",
        dtype="float32",
        name="state_probabilities",
    )(hidden)
    model = tf.keras.Model(inputs=inputs, outputs=probabilities, name="healthhack_tcn")
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(
            learning_rate=learning_rate,
            weight_decay=1e-4,
            clipnorm=1.0,
        ),
        loss=AsymmetricSparseCrossentropy(utility_weight=1.0),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )
    return model


def history_as_json(history: tf.keras.callbacks.History) -> dict[str, list[float]]:
    """Convert Keras history scalars to JSON-native floats."""

    return {
        name: [float(value) for value in values]
        for name, values in history.history.items()
    }


def model_description(model: tf.keras.Model) -> dict[str, Any]:
    """Return compact architecture information for the metrics artifact."""

    return {
        "type": "dilated_residual_temporal_cnn",
        "parameter_count": int(model.count_params()),
        "sequence_length": ROWS_PER_ENCOUNTER,
        "feature_count": len(FEATURE_NAMES),
        "dilations": [1, 2, 4, 8, 16, 32],
    }
