"""Train and freeze the comparison before opening the held-out partition."""
import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from churnguard.data.dataset import features_and_target, load_dataset
from churnguard.evaluation.metrics import classification_metrics, select_threshold
from churnguard.features.preprocess import build_preprocessor
from churnguard.training.eda import write_eda

SEED = 42
FOLDS = 5
RAW_DIR = Path("data/raw")
TRAINING_DIR = Path("models/checkpoint")


def make_splits(target) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    train, holdout = train_test_split(
        np.arange(len(target)), test_size=0.2, stratify=target, random_state=SEED
    )
    splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    folds = [valid for _, valid in splitter.split(train, target.iloc[train])]
    return train, holdout, folds


def cross_validate(model: Pipeline, features, target, folds, *, fit=None) -> tuple[np.ndarray, list[float]]:
    probabilities = np.empty(len(target))
    fold_scores = []
    rows = np.arange(len(target))
    for valid in folds:
        fit_rows = np.setdiff1d(rows, valid)
        estimator = clone(model)
        fit_features, fit_target = features.iloc[fit_rows], target.iloc[fit_rows]
        if fit is None:
            estimator.fit(fit_features, fit_target)
        else:
            fit(estimator, fit_features, fit_target)
        predictions = estimator.predict_proba(features.iloc[valid])[:, 1]
        probabilities[valid] = predictions
        fold_scores.append(float(roc_auc_score(target.iloc[valid], predictions)))
    return probabilities, fold_scores


def logistic_pipeline() -> Pipeline:
    return Pipeline([
        ("preprocess", build_preprocessor(scale=True)),
        ("model", LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=SEED)),
    ])


def forest_pipeline(leaf: int) -> Pipeline:
    return Pipeline([
        ("preprocess", build_preprocessor(scale=False)),
        ("model", RandomForestClassifier(
            n_estimators=300, min_samples_leaf=leaf, random_state=SEED, n_jobs=-1
        )),
    ])


def train_checkpoint(raw_dir: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"Choose a new training output directory: {output}")
    frame, digest = load_dataset(raw_dir)
    features, target = features_and_target(frame)
    train, holdout, folds = make_splits(target)
    training_features, training_target = features.iloc[train], target.iloc[train]

    baseline = logistic_pipeline()
    base_prob, base_scores = cross_validate(baseline, training_features, training_target, folds)
    forest_trials = {}
    forest_predictions = {}
    for leaf in (1, 5, 10):
        predictions, scores = cross_validate(
            forest_pipeline(leaf), training_features, training_target, folds
        )
        forest_predictions[leaf] = predictions
        forest_trials[leaf] = scores
    selected_leaf = max(
        forest_trials, key=lambda leaf: (float(np.mean(forest_trials[leaf])), leaf)
    )
    candidates = {
        "logistic_regression": (baseline, base_prob, base_scores),
        "random_forest": (
            forest_pipeline(selected_leaf), forest_predictions[selected_leaf],
            forest_trials[selected_leaf],
        ),
    }
    manifest = {
        "dataset_sha256": digest,
        "seed": SEED,
        "train_rows": train.tolist(),
        "holdout_rows": holdout.tolist(),
        "validation_rows": [train[fold].tolist() for fold in folds],
        "forest_trials": {
            str(leaf): {"fold_roc_auc": scores, "mean_roc_auc": float(np.mean(scores))}
            for leaf, scores in forest_trials.items()
        },
        "models": {},
        "environment": {
            "python": platform.python_version(),
            **{name: version(name) for name in (
                "scikit-learn", "numpy", "scipy", "pandas", "joblib", "matplotlib"
            )},
        },
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".churnguard-", dir=output.parent) as temp:
        staged = Path(temp) / "run"
        staged.mkdir()
        write_eda(training_features, training_target, staged)
        for name, (pipeline, predictions, scores) in candidates.items():
            threshold = select_threshold(training_target, predictions)
            fitted = pipeline.fit(training_features, training_target)
            artifact = staged / f"{name}.joblib"
            joblib.dump(fitted, artifact, compress=3)
            manifest["models"][name] = {
                "model_parameters": fitted.named_steps["model"].get_params(),
                "threshold": threshold,
                "fold_roc_auc": scores,
                "mean_fold_roc_auc": float(np.mean(scores)),
                "out_of_fold": classification_metrics(training_target, predictions, threshold),
                "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            }
        (staged / "training.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staged.rename(output.resolve())
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=TRAINING_DIR)
    args = parser.parse_args()
    result = train_checkpoint(args.raw_dir, args.output_dir)
    for name, model in result["models"].items():
        print(f"{name}  CV ROC-AUC {model['mean_fold_roc_auc']:.3f}"
              f"  threshold {model['threshold']:.6f}")
    print(f"Saved training evidence and models to {args.output_dir}")


if __name__ == "__main__":
    main()
