import unittest

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline

from churnguard.data.acquire import COLUMNS
from churnguard.data.dataset import features_and_target
from churnguard.evaluation.holdout import verify_partitions
from churnguard.evaluation.metrics import select_threshold
from churnguard.features.preprocess import NUMERIC, build_preprocessor
from churnguard.training.checkpoint import cross_validate, logistic_pipeline, make_splits


class ReadFirstNumericFeature(ClassifierMixin, BaseEstimator):
    def fit(self, features, target):
        self.classes_ = np.unique(target)
        return self

    def predict_proba(self, features):
        positive = np.asarray(features)[:, 0]
        return np.column_stack([1 - positive, positive])


def example_features(rows):
    return pd.DataFrame({
        column: np.zeros(rows) if column in NUMERIC else ["known"] * rows
        for column in COLUMNS if column not in {"Churn", "customerID"}
    })


class CheckpointTests(unittest.TestCase):
    def test_validation_uses_fold_imputation_only(self):
        features = example_features(8)
        features["SeniorCitizen"] = [0.0, 0.0, 0.0, np.nan, 1.0, 1.0, 1.0, np.nan]
        target = pd.Series([0, 1, 0, 1, 0, 1, 0, 1])
        model = Pipeline([
            ("preprocess", build_preprocessor(scale=False)),
            ("model", ReadFirstNumericFeature()),
        ])
        probabilities, _ = cross_validate(
            model, features, target, [np.arange(4), np.arange(4, 8)]
        )
        self.assertEqual(probabilities[3], 1.0)
        self.assertEqual(probabilities[7], 0.0)

    def test_inference_accepts_unseen_categorical_value(self):
        frame = example_features(10).assign(customerID="excluded", Churn=["Yes", "No"] * 5)
        features, target = features_and_target(frame)
        self.assertNotIn("customerID", features)
        self.assertNotIn("Churn", features)
        model = logistic_pipeline().fit(features, target)
        unseen = features.iloc[:1].assign(Contract="new category")
        self.assertAlmostEqual(model.predict_proba(unseen).sum(), 1.0)

    def test_saved_partitions_are_disjoint_and_complete(self):
        target = pd.Series([0] * 75 + [1] * 25)
        train, holdout, folds = make_splits(target)
        self.assertEqual(len(holdout), 20)
        self.assertEqual(target.iloc[holdout].sum(), 5)
        manifest = {
            "train_rows": train.tolist(),
            "holdout_rows": holdout.tolist(),
            "validation_rows": [train[fold].tolist() for fold in folds],
        }
        self.assertEqual(verify_partitions(manifest, len(target)), holdout.tolist())
        manifest["holdout_rows"][0] = int(train[0])
        with self.assertRaisesRegex(ValueError, "disjoint"):
            verify_partitions(manifest, len(target))

    def test_threshold_prefers_half_when_it_has_best_f1(self):
        self.assertEqual(select_threshold([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 0.5)
        self.assertEqual(select_threshold([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4]), 0.3)


if __name__ == "__main__":
    unittest.main()
