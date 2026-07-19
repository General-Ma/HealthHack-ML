import unittest

import numpy as np

from healthhack_ml.pipeline import (
    DOCUMENTED_REWARD,
    FEATURE_NAMES,
    ROWS_PER_ENCOUNTER,
    PredictionPolicy,
    apply_prediction_policy,
    build_features,
    centered_probability_mean,
    documented_reward_score,
    sequence_utility_actions,
)


class PipelineTests(unittest.TestCase):
    def test_feature_shape_and_finiteness(self) -> None:
        vitals = np.full((2, ROWS_PER_ENCOUNTER, 5), 80, dtype=np.float32)
        static = np.zeros((2, 18), dtype=np.float32)
        features = build_features(vitals, static)
        self.assertEqual(features.shape, (2 * ROWS_PER_ENCOUNTER, len(FEATURE_NAMES)))
        self.assertTrue(np.isfinite(features).all())

    def test_smoothing_does_not_cross_encounters(self) -> None:
        probabilities = np.zeros((2 * ROWS_PER_ENCOUNTER, 4), dtype=np.float64)
        probabilities[:ROWS_PER_ENCOUNTER, 0] = 1
        probabilities[ROWS_PER_ENCOUNTER:, 3] = 1
        smoothed = centered_probability_mean(probabilities, 2, window=25)
        self.assertTrue(np.all(smoothed[0, :, 3] == 0))
        self.assertTrue(np.all(smoothed[1, :, 0] == 0))

    def test_documented_reward_matches_matrix(self) -> None:
        labels = np.array([0, 1, 2])
        actions = np.array([0, 1, 2])
        expected = int(np.diag(DOCUMENTED_REWARD).sum())
        self.assertEqual(documented_reward_score(labels, actions), expected)

    def test_dead_prediction_is_absorbing(self) -> None:
        probabilities = np.zeros((ROWS_PER_ENCOUNTER, 4), dtype=np.float64)
        probabilities[:, 0] = 0.9
        probabilities[:, 3] = 0.1
        probabilities[400:410, 3] = 0.95
        probabilities[400:410, 0] = 0.05
        policy = PredictionPolicy(
            dead_probability_threshold=0.8,
            dead_min_consecutive=3,
        )
        predictions, _ = apply_prediction_policy(probabilities, 1, policy)
        self.assertTrue(np.all(predictions[:400] != 3))
        self.assertTrue(np.all(predictions[400:] == 3))

    def test_transition_penalty_suppresses_single_alarm(self) -> None:
        probabilities = np.zeros((1, ROWS_PER_ENCOUNTER, 4), dtype=np.float64)
        probabilities[:, :, 0] = 0.9
        probabilities[:, :, 1] = 0.1
        probabilities[:, 100, 0] = 0.4
        probabilities[:, 100, 1] = 0.6
        local = sequence_utility_actions(probabilities, 1, 1, 0)
        stable = sequence_utility_actions(probabilities, 1, 1, 5)
        self.assertEqual(local[0, 100], 1)
        self.assertEqual(stable[0, 100], 0)

    def test_alarm_gate_suppresses_low_confidence_alarm(self) -> None:
        probabilities = np.zeros((ROWS_PER_ENCOUNTER, 4), dtype=np.float64)
        probabilities[:, 0] = 0.4
        probabilities[:, 1] = 0.6
        alarm_probabilities = np.full(ROWS_PER_ENCOUNTER, 0.1)
        policy = PredictionPolicy(
            alarm_model_weight=1.0,
            alarm_probability_threshold=0.8,
        )
        predictions, _ = apply_prediction_policy(
            probabilities, 1, policy, alarm_probabilities
        )
        self.assertTrue(np.all(predictions == 0))

    def test_alarm_gate_assigns_crisis_after_confirmation(self) -> None:
        probabilities = np.zeros((ROWS_PER_ENCOUNTER, 4), dtype=np.float64)
        probabilities[:, 0] = 0.2
        probabilities[:, 1] = 0.2
        probabilities[:, 2] = 0.6
        alarm_probabilities = np.full(ROWS_PER_ENCOUNTER, 0.9)
        policy = PredictionPolicy(
            alarm_model_weight=1.0,
            alarm_probability_threshold=0.8,
            crisis_conditional_probability_threshold=0.5,
        )
        predictions, _ = apply_prediction_policy(
            probabilities, 1, policy, alarm_probabilities
        )
        self.assertTrue(np.all(predictions == 2))


if __name__ == "__main__":
    unittest.main()
