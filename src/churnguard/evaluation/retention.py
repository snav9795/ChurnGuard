"""Historical top-K review outcomes on the frozen holdout."""
import numpy as np
import pandas as pd

from churnguard.evaluation.holdout import verify_partitions
from churnguard.scoring import load_model


def cumulative_hits(scores, labels):
    """Use original holdout order for ties and include the zero-review origin."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    return np.r_[0, np.asarray(labels)[order].cumsum()]


def retention_curves(directory, manifest, features, target):
    indices = verify_partitions(manifest, len(features))
    accounts = features.iloc[indices]
    labels = target.iloc[indices]
    if not 0 < labels.sum() < len(labels):
        raise ValueError("The comparison needs both churners and non-churners.")
    curves = pd.DataFrame({"reviews": np.arange(len(labels) + 1)})
    for name in manifest["models"]:
        pipeline = load_model(directory, name, manifest)
        if name == "random_forest":
            # Fixed tree reduction order keeps tied scores reproducible.
            pipeline.set_params(model__n_jobs=1)
        scores = pipeline.predict_proba(accounts)[:, 1]
        curves[name] = cumulative_hits(scores, labels)
    curves["random"] = curves.reviews * labels.mean()
    return curves
