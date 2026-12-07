import contextlib
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from logistics_experiment.__main__ import main, run_models
from logistics_experiment.config import Config
from logistics_experiment.data import (
    COORDINATES, FEATURES, PROXIES, SOURCE_TARGETS, feature_matrix,
    load_dataset, prepare_data, proxy_inputs, split_records, synthetic_dataset,
    validate_dataset,
)
from logistics_experiment.optimize import (
    eligible_record_search, eligible_records, genetic_search, match_waypoints,
    objective, profile_bounds, score_profiles,
)


def predictor(scaled_features):
    return np.column_stack((scaled_features[:, 0], scaled_features[:, 1]))


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.frame = synthetic_dataset(25, 7)
        self.frame["timestamp"] = pd.date_range("2026-01-01", periods=25, freq="D")
        self.frame[SOURCE_TARGETS[0]] = 0.3
        self.frame[SOURCE_TARGETS[1]] = 123.0
        self.config = Config(population_size=8, generations=5)
        self.prepared = prepare_data(self.frame, self.config)

    def test_csv_loading_preserves_source_targets(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.csv"
            self.frame.to_csv(path, index=False)
            data = load_dataset(path)
        self.assertEqual(len(data), 25)
        np.testing.assert_allclose(data[list(SOURCE_TARGETS)], self.frame[list(SOURCE_TARGETS)])

    def test_missing_csv_has_no_synthetic_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "Could not read the CSV"):
                load_dataset(Path(folder) / "absent.csv")

    def test_missing_column_rejected(self):
        with self.assertRaisesRegex(ValueError, "Required columns missing"):
            validate_dataset(self.frame.drop(columns=FEATURES[0]))

    def test_invalid_model_and_source_values_rejected(self):
        data = self.frame.copy()
        data[FEATURES[0]] = "invalid"
        with self.assertRaisesRegex(ValueError, FEATURES[0]):
            validate_dataset(data)
        data = self.frame.copy()
        data[SOURCE_TARGETS[1]] = np.inf
        with self.assertRaisesRegex(ValueError, SOURCE_TARGETS[1]):
            validate_dataset(data)

    def test_missing_features_dropped_but_source_target_and_coordinate_gaps_retained(self):
        data = self.frame.copy()
        data.loc[0, FEATURES[0]] = np.nan
        data.loc[1, SOURCE_TARGETS[0]] = np.nan
        data.loc[1, COORDINATES[0]] = np.nan
        result = validate_dataset(data)
        self.assertEqual(len(result), 24)
        self.assertTrue(result.loc[0, [SOURCE_TARGETS[0], COORDINATES[0]]].isna().all())
        with self.assertRaisesRegex(ValueError, "No records"):
            validate_dataset(data.assign(**{FEATURES[0]: np.nan}))

    def test_reproducible_proxies_and_untouched_original_values(self):
        other = prepare_data(self.frame, self.config)
        for name in ("train", "validation", "test"):
            current = getattr(self.prepared, name)
            np.testing.assert_array_equal(current.targets, getattr(other, name).targets)
            np.testing.assert_array_equal(current.records[list(PROXIES)], current.targets)
            np.testing.assert_array_equal(
                current.records[list(SOURCE_TARGETS)],
                self.frame.loc[current.records.index, list(SOURCE_TARGETS)],
            )
        self.assertFalse(set(PROXIES).intersection(self.frame.columns))

    def test_three_splits_are_disjoint_and_seeded(self):
        parts = split_records(
            self.frame, seed=42, validation_fraction=0.2, test_fraction=0.2,
            chronological=False,
        )
        self.assertEqual([len(x) for x in parts], [15, 5, 5])
        self.assertEqual(set().union(*(set(x.index) for x in parts)), set(self.frame.index))
        for actual, expected in zip(parts, (self.prepared.train, self.prepared.validation, self.prepared.test)):
            np.testing.assert_array_equal(actual.index, expected.records.index)

    def test_chronological_split_sorts_and_rejects_overlapping_times(self):
        config = replace(self.config, chronological=True)
        result = prepare_data(self.frame.iloc[::-1], config)
        self.assertLess(result.train.records.timestamp.max(), result.validation.records.timestamp.min())
        self.assertLess(result.validation.records.timestamp.max(), result.test.records.timestamp.min())
        with self.assertRaisesRegex(ValueError, "tied timestamps"):
            prepare_data(self.frame.assign(timestamp="2026-01-01"), config)
        with self.assertRaisesRegex(ValueError, "parseable timestamps"):
            prepare_data(self.frame.assign(timestamp="invalid"), config)

    def test_holdout_extremes_do_not_change_any_train_fitted_transforms(self):
        altered = self.frame.copy()
        held = self.prepared.validation.records.index.union(self.prepared.test.records.index)
        altered.loc[held, list(FEATURES)] = 100000
        second = prepare_data(altered, self.config)
        for name, attribute in (("feature_scaler", "mean_"), ("target_scaler", "data_max_")):
            np.testing.assert_array_equal(
                getattr(getattr(self.prepared, name), attribute),
                getattr(getattr(second, name), attribute),
            )
        np.testing.assert_array_equal(self.prepared.train.targets, second.train.targets)
        np.testing.assert_allclose(
            second.validation.features, second.feature_scaler.transform(feature_matrix(second.validation.records))
        )
        rng = np.random.default_rng(np.random.SeedSequence(self.config.seed).spawn(3)[2])
        test_noise = rng.normal(scale=(self.config.risk_noise, self.config.cost_noise), size=(5, 2))
        train_cost = proxy_inputs(self.prepared.train.records)[:, 1]
        test_cost = proxy_inputs(second.test.records)[:, 1]
        expected = 50 + 450 * (test_cost - train_cost.min()) / np.ptp(train_cost) + test_noise[:, 1]
        np.testing.assert_allclose(second.test.targets[:, 1], expected)

    def test_ga_bounds_and_batched_predictions(self):
        low, high = profile_bounds(self.prepared)
        snapshots = []

        def inspect(features):
            snapshots.append(len(features))
            candidates = self.prepared.feature_scaler.inverse_transform(features)
            self.assertTrue((candidates >= low - 1e-10).all())
            self.assertTrue((candidates <= high + 1e-10).all())
            return predictor(features)

        config = replace(self.config, mutation_rate=1.0)
        _, _, history = genetic_search(self.prepared, inspect, config)
        self.assertEqual(snapshots, [config.population_size] * config.generations)
        self.assertEqual(history, sorted(history, reverse=True))

    def test_ga_reproducibility(self):
        first = genetic_search(self.prepared, predictor, self.config)
        second = genetic_search(self.prepared, predictor, self.config)
        np.testing.assert_array_equal(first[0], second[0])
        self.assertEqual(first[1:], second[1:])

    def test_objective_weights_and_invalid_predictor_output(self):
        config = replace(self.config, risk_weight=2, cost_weight=6)
        np.testing.assert_allclose(objective([[1, 0], [0, 1]], config), [0.25, 0.75])
        with self.assertRaisesRegex(ValueError, "finite"):
            objective([[np.nan, 1]], config)
        with self.assertRaisesRegex(ValueError, "risk and cost pair"):
            genetic_search(self.prepared, lambda x: np.ones(len(x)), config)

    def test_eligible_record_baseline_scores_the_training_pool(self):
        pool = eligible_records(self.prepared)
        expected = score_profiles(feature_matrix(pool), predictor, self.prepared.feature_scaler, self.config)
        candidate, score = eligible_record_search(self.prepared, predictor, self.config)
        self.assertEqual(score, expected.min())
        np.testing.assert_array_equal(candidate, feature_matrix(pool)[expected.argmin()])

    def test_knn_returns_distances_from_training_only(self):
        candidate = feature_matrix(self.prepared.train.records)[0]
        results = match_waypoints(candidate, self.prepared, 100)
        self.assertEqual(len(results), len(self.prepared.train.records))
        self.assertEqual(results.index[0], self.prepared.train.records.index[0])
        self.assertEqual(results.feature_distance.iloc[0], 0)
        self.assertTrue(results.feature_distance.is_monotonic_increasing)
        self.assertTrue(set(results.index).isdisjoint(self.prepared.validation.records.index))
        self.assertTrue(set(results.index).isdisjoint(self.prepared.test.records.index))
        query = self.prepared.feature_scaler.transform(candidate.reshape(1, -1))
        expected = np.linalg.norm(
            self.prepared.feature_scaler.transform(feature_matrix(results)) - query, axis=1
        )
        np.testing.assert_allclose(results.feature_distance, expected)

    def test_invalid_coordinate_exclusion_and_empty_pool_error(self):
        data = self.frame.copy()
        bad_index = self.prepared.train.records.index[0]
        data.loc[bad_index, COORDINATES[0]] = 91
        cleaned = prepare_data(validate_dataset(data), self.config)
        self.assertNotIn(bad_index, eligible_records(cleaned).index)
        data[COORDINATES[1]] = np.nan
        empty = prepare_data(validate_dataset(data), self.config)
        with self.assertRaisesRegex(ValueError, "No training records"):
            match_waypoints(feature_matrix(empty.train.records)[0], empty, 5)

    def test_invalid_config_split_and_candidate(self):
        for settings in ({"risk_weight": 0, "cost_weight": 0}, {"mutation_rate": 1.01},
                         {"neighbors": 0}, {"seed": -1}, {"test_fraction": 0.9}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                Config(**settings)
        with self.assertRaisesRegex(ValueError, "Too few records"):
            prepare_data(self.frame.head(4), self.config)
        with self.assertRaisesRegex(ValueError, "finite"):
            match_waypoints([np.nan] * len(FEATURES), self.prepared, 2)

    def test_cli_prepare_does_not_fit_models(self):
        with patch("logistics_experiment.__main__.run_models") as train:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                main(["--synthetic", "25", "--config", "config/smoke.json"])
            train.assert_not_called()
        summary = json.loads(output.getvalue())
        self.assertFalse(summary["training"])
        self.assertEqual(summary["rows"], {"train": 15, "validation": 5, "test": 5})

    def test_comparison_uses_shared_targets_and_inverse_scaled_metrics(self):
        class ExactOnTest:
            def __call__(self, features):
                if features is self.prepared.test.features:
                    return self.prepared.target_scaler.transform(self.prepared.test.targets)
                return predictor(features)

        mock_predictor = ExactOnTest()
        mock_predictor.prepared = self.prepared
        with patch("logistics_experiment.models.fit_predictors", return_value=[
            ("stub_a", mock_predictor), ("stub_b", mock_predictor)
        ]) as fit:
            results = run_models(self.prepared, self.config)
        fit.assert_called_once_with(self.prepared, self.config)
        self.assertEqual(results["stub_a"], results["stub_b"])
        self.assertAlmostEqual(results["stub_a"]["test_proxy_metrics"]["cost_proxy"]["mae"], 0)
        self.assertAlmostEqual(results["stub_b"]["test_proxy_metrics"]["risk_proxy"]["r2"], 1)
