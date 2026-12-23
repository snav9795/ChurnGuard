import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from churnguard.data.dataset import features_and_target, load_dataset
from churnguard.evaluation.holdout import verify_partitions
from churnguard.evaluation.metrics import classification_metrics


class FinalReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = Path("models/final")
        if not (cls.directory / "results.json").exists():
            raise unittest.SkipTest("Train the final release first.")
        cls.manifest = json.loads((cls.directory / "results.json").read_text(encoding="utf-8"))
        frame, digest = load_dataset(Path("data/raw"))
        if digest != cls.manifest["dataset_sha256"]:
            raise ValueError("Data provenance mismatch")
        cls.features, cls.target = features_and_target(frame)
        cls.holdout = verify_partitions(cls.manifest, len(frame))

    def test_retention_capacity(self):
        from churnguard.evaluation.retention import cumulative_hits, retention_curves

        curves = retention_curves(self.directory, self.manifest, self.features, self.target)
        capacities = [0, 100, 200, 300, 400, 500, 1409]
        expected = {
            "logistic_regression": [0, 73, 144, 198, 235, 270, 374],
            "random_forest": [0, 82, 141, 198, 238, 279, 374],
            "xgboost": [0, 81, 144, 199, 242, 278, 374],
        }
        for name, counts in expected.items():
            self.assertEqual(curves.loc[capacities, name].tolist(), counts)
            self.assertTrue(curves[name].diff().dropna().isin([0, 1]).all())
        self.assertAlmostEqual(curves["random"].iat[-1], 374)
        self.assertAlmostEqual(144 / curves["random"].iat[200], 2.71, places=2)
        np.testing.assert_array_equal(cumulative_hits([0.2, 0.7, 0.7], [1, 0, 1]), [0, 0, 1, 2])

    def test_frozen_models_reproduce_holdout(self):
        from churnguard.scoring import load_model

        for name, metadata in self.manifest["models"].items():
            with self.subTest(model=name):
                pipeline = load_model(self.directory, name, self.manifest)
                probabilities = pipeline.predict_proba(self.features.iloc[self.holdout])[:, 1]
                actual = classification_metrics(self.target.iloc[self.holdout], probabilities, metadata["threshold"])
                expected = self.manifest["holdout"]["models"][name]
                self.assertEqual(actual["confusion_matrix"], expected["confusion_matrix"])
                for metric in ("roc_auc", "precision", "recall", "f1"):
                    self.assertAlmostEqual(actual[metric], expected[metric])

    def test_scoring_paths_and_tree_explanations(self):
        from churnguard.scoring import explain, load_model, score

        rows = self.features.iloc[self.holdout[:5]]
        for name in ("random_forest", "xgboost"):
            with self.subTest(model=name):
                pipeline = load_model(self.directory, name, self.manifest)
                threshold = self.manifest["models"][name]["threshold"]
                batch = score(pipeline, rows, threshold)
                individual = score(pipeline, rows.iloc[:1], threshold)
                np.testing.assert_allclose(batch.churn_score.iloc[0], individual.churn_score.iloc[0])
                self.assertEqual(batch.decision.iloc[0], individual.decision.iloc[0])
                values, _, _ = explain(pipeline, name, rows)
                self.assertEqual(values.shape, (5, 19))
        with self.assertRaisesRegex(ValueError, "tenure"):
            score(pipeline, rows.assign(tenure=-1), threshold)
        with self.assertRaisesRegex(ValueError, "Missing"):
            score(pipeline, rows.drop(columns="tenure"), threshold)
