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
