"""Train the final comparison using shared folds and frozen decision cutoffs."""
import argparse
import hashlib
import json
import platform
from functools import partial
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as SamplingPipeline
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from churnguard.data.dataset import features_and_target, load_dataset
from churnguard.evaluation.metrics import classification_metrics, select_threshold
from churnguard.features.preprocess import CATEGORICAL, NUMERIC, build_preprocessor
from churnguard.training.checkpoint import (
    RAW_DIR, SEED, cross_validate, forest_pipeline, logistic_pipeline, make_splits,
)
from churnguard.training.eda import write_eda

FINAL_DIR = Path("models/final")
STRATEGIES = ("unweighted", "balanced", "smotenc")


def ensemble_pipeline(family: str, setting: int, strategy: str):
    if family == "random_forest":
        pipeline = forest_pipeline(setting).set_params(model__n_jobs=4)
    else:
        pipeline = SamplingPipeline([
            ("preprocess", build_preprocessor(scale=False)),
            ("model", XGBClassifier(
                n_estimators=180, max_depth=setting, learning_rate=0.05,
                subsample=0.85, colsample_bytree=0.85, objective="binary:logistic",
                eval_metric="logloss", tree_method="hist", n_jobs=4, random_state=SEED,
            )),
        ])
    if strategy != "smotenc":
        return pipeline

    categories = ("SeniorCitizen", *CATEGORICAL)
    continuous = tuple(name for name in NUMERIC if name not in categories)
    impute = ColumnTransformer([
        ("continuous", Pipeline([
            ("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
        ]), list(continuous)),
        ("categories", SimpleImputer(strategy="most_frequent"), list(categories)),
    ], verbose_feature_names_out=False).set_output(transform="pandas")
    return SamplingPipeline([
        ("impute", impute),
        ("resample", SMOTENC(categorical_features=list(categories), random_state=SEED)),
        *pipeline.steps,
    ])


def transform_features(pipeline, features):
    """Apply the inference-time transforms, skipping train-only resampling."""
    if "impute" in pipeline.named_steps:
        features = pipeline.named_steps["impute"].transform(features)
    return pipeline.named_steps["preprocess"].transform(features)


def fit_pipeline(pipeline, features, target, *, strategy):
    if strategy == "balanced":
        return pipeline.fit(
            features, target, model__sample_weight=compute_sample_weight("balanced", target)
        )
    return pipeline.fit(features, target)


def candidates():
    yield "logistic_regression", "regularization_c", 1.0, "unweighted", logistic_pipeline()
    for family, parameter, settings in (
        ("random_forest", "min_samples_leaf", (1, 5, 10)),
        ("xgboost", "max_depth", (2, 3, 4)),
    ):
        for setting in settings:
            for strategy in STRATEGIES:
                yield family, parameter, setting, strategy, ensemble_pipeline(family, setting, strategy)


def train_final(raw_dir: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"Choose a new final output directory: {output}")
    frame, digest = load_dataset(raw_dir)
    features, target = features_and_target(frame)
    train, holdout, folds = make_splits(target)
    x_train, y_train = features.iloc[train], target.iloc[train]
    trials, winners = [], {}
    for family, parameter, setting, strategy, pipeline in candidates():
        fit = partial(fit_pipeline, strategy=strategy)
        probabilities, scores = cross_validate(pipeline, x_train, y_train, folds, fit=fit)
        trial = {
            "family": family, "parameter": parameter, "setting": setting,
            "strategy": strategy, "fold_roc_auc": scores, "mean_fold_roc_auc": float(np.mean(scores)),
        }
        trials.append(trial)
        print(f"{family:20} {strategy:10} {parameter}={setting:g}  AUC {trial['mean_fold_roc_auc']:.5f}",
              flush=True)
        if family not in winners or trial["mean_fold_roc_auc"] > winners[family][0]["mean_fold_roc_auc"]:
            winners[family] = trial, pipeline, probabilities

    selected = max(("random_forest", "xgboost"), key=lambda name: winners[name][0]["mean_fold_roc_auc"])
    manifest = {
        "dataset_sha256": digest, "seed": SEED, "train_rows": train.tolist(),
        "holdout_rows": holdout.tolist(), "validation_rows": [train[fold].tolist() for fold in folds],
        "dashboard_model": selected, "trials": trials, "models": {},
        "environment": {
            "python": platform.python_version(),
            **{name: version(name) for name in (
                "scikit-learn", "numpy", "scipy", "pandas", "joblib", "matplotlib",
                "xgboost", "imbalanced-learn", "shap", "streamlit",
            )},
        },
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".churnguard-final-", dir=output.parent) as temp:
        staged = Path(temp) / "run"
        staged.mkdir()
        write_eda(x_train, y_train, staged)
        # Freeze settings, thresholds and fitted models before scoring any holdout row.
        for family, (trial, pipeline, probabilities) in winners.items():
            cutoff = select_threshold(y_train, probabilities)
            fitted = fit_pipeline(pipeline, x_train, y_train, strategy=trial["strategy"])
            artifact = staged / f"{family}.joblib"
            joblib.dump(fitted, artifact, compress=3)
            manifest["models"][family] = {
                **trial, "threshold": cutoff, "parameters": {
                    name: ("NaN" if isinstance(value, float) and np.isnan(value) else value)
                    for name, value in fitted.named_steps["model"].get_params().items()
                },
                "validation": classification_metrics(y_train, probabilities, cutoff),
                "validation_at_0_5": classification_metrics(y_train, probabilities, 0.5),
                "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            }
            if family == selected:
                names = fitted.named_steps["preprocess"].get_feature_names_out().tolist()
                transformed = sparse.csr_matrix(transform_features(fitted, x_train))
                sparse.save_npz(staged / "training_features.npz", transformed)
                np.save(staged / "training_labels.npy", y_train.to_numpy())
                (staged / "feature_names.json").write_text(json.dumps(names, indent=2), encoding="utf-8")

        # Joblib artifacts here were trained in this process.
        result = {}
        for family, model in manifest["models"].items():
            pipeline = joblib.load(staged / f"{family}.joblib")
            probabilities = pipeline.predict_proba(features.iloc[holdout])[:, 1]
            result[family] = classification_metrics(target.iloc[holdout], probabilities, model["threshold"])
        manifest["holdout"] = {"rows": len(holdout), "churn_count": int(target.iloc[holdout].sum()), "models": result}
        (staged / "results.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.rename(output.resolve())
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=FINAL_DIR)
    args = parser.parse_args()
    result = train_final(args.raw_dir, args.output_dir)
    print(json.dumps(result["holdout"], indent=2))
    print(f"Saved final comparison to {args.output_dir}")


if __name__ == "__main__":
    main()
