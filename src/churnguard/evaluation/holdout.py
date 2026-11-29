"""Compare frozen models on the saved held-out partition."""
import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np

from churnguard.data.acquire import atomic_write
from churnguard.data.dataset import features_and_target, load_dataset
from churnguard.evaluation.metrics import classification_metrics
from churnguard.training.checkpoint import FOLDS, RAW_DIR, TRAINING_DIR


def verify_partitions(manifest: dict, rows: int) -> list[int]:
    training = manifest["train_rows"]
    holdout = manifest["holdout_rows"]
    folds = manifest["validation_rows"]
    combined = training + holdout
    if not training or not holdout or sorted(combined) != list(range(rows)):
        raise ValueError("Training and holdout must be disjoint and cover the dataset.")
    if len(folds) != FOLDS or not all(folds):
        raise ValueError("Expected five nonempty validation folds.")
    if sorted(row for fold in folds for row in fold) != sorted(training):
        raise ValueError("Validation folds must partition the training rows.")
    return holdout


def evaluate_checkpoint(raw_dir: Path, training_dir: Path, output: Path) -> dict:
    manifest = json.loads((training_dir / "training.json").read_text(encoding="utf-8"))
    frame, digest = load_dataset(raw_dir)
    if manifest["dataset_sha256"] != digest:
        raise ValueError("Training manifest and evaluation dataset do not match.")
    if manifest["environment"]["scikit-learn"] != version("scikit-learn"):
        raise ValueError("Use the scikit-learn version recorded in training.json.")

    features, target = features_and_target(frame)
    holdout = verify_partitions(manifest, len(frame))
    holdout_features, holdout_target = features.iloc[holdout], target.iloc[holdout]
    result = {
        "dataset_sha256": digest,
        "holdout_rows": len(holdout),
        "churn_positive": int(holdout_target.sum()),
        "models": {},
    }
    for name in ("logistic_regression", "random_forest"):
        model = manifest["models"][name]
        artifact = training_dir / f"{name}.joblib"
        if hashlib.sha256(artifact.read_bytes()).hexdigest() != model["artifact_sha256"]:
            raise ValueError(f"Artifact for {name} differs from the frozen training run.")
        # Load only trusted, locally generated joblib artifacts.
        pipeline = joblib.load(artifact)
        threshold = model["threshold"]
        probabilities = pipeline.predict_proba(holdout_features)[:, 1]
        result["models"][name] = {
            "threshold": threshold,
            **classification_metrics(holdout_target, probabilities, threshold),
        }

    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(output, (json.dumps(result, indent=2) + "\n").encode("utf-8"))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--training-dir", type=Path, default=TRAINING_DIR,
                        help="Directory containing trusted locally trained models")
    parser.add_argument("--output", type=Path, default=Path("reports/checkpoint/heldout.json"))
    args = parser.parse_args()
    result = evaluate_checkpoint(args.raw_dir, args.training_dir, args.output)
    for name, metrics in result["models"].items():
        print(f"{name}  ROC-AUC {metrics['roc_auc']:.3f}  precision {metrics['precision']:.3f}"
              f"  recall {metrics['recall']:.3f}  F1 {metrics['f1']:.3f}")
    print(f"Saved held-out results to {args.output}")


if __name__ == "__main__":
    main()
