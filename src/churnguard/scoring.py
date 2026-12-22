"""Load trusted training artifacts and score or explain customer records."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

from churnguard.features.preprocess import CATEGORICAL, NUMERIC
from churnguard.training.final import transform_features

LABELS = {"logistic_regression": "Logistic regression", "random_forest": "Random Forest", "xgboost": "XGBoost"}
FEATURES = (*NUMERIC, *CATEGORICAL)


def load_model(directory: Path, name: str, manifest):
    artifact = directory / f"{name}.joblib"
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != manifest["models"][name]["artifact_sha256"]:
        raise ValueError(f"Model artifact failed integrity verification: {name}")
    return joblib.load(artifact)


def load_manifest(directory: Path):
    return json.loads((directory / "results.json").read_text(encoding="utf-8"))


def validate_features(frame: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(FEATURES) - set(frame.columns))
    extra = sorted(set(frame.columns) - {*FEATURES, "customerID"})
    if frame.empty or missing or extra or not frame.columns.is_unique:
        raise ValueError(f"Provide at least one row and the customer feature headers. Missing: {missing}. Unexpected: {extra}.")
    clean = frame.loc[:, list(FEATURES)].copy()
    for name in NUMERIC:
        values = clean[name].replace(r"^\s*$", np.nan, regex=True)
        numeric = pd.to_numeric(values, errors="coerce")
        invalid = (values.notna() & numeric.isna()) | numeric.lt(0) | np.isinf(numeric)
        if name != "TotalCharges":
            invalid |= numeric.isna()
        if name == "SeniorCitizen":
            invalid |= ~numeric.isin([0, 1])
        if name == "tenure":
            invalid |= numeric.mod(1).ne(0)
        if invalid.any():
            raise ValueError(f"Invalid {name} on data row {np.flatnonzero(invalid)[0] + 1}.")
        clean[name] = numeric
    for name in CATEGORICAL:
        clean[name] = clean[name].astype("string").str.strip()
        invalid = clean[name].fillna("").eq("")
        if invalid.any():
            raise ValueError(f"Missing {name} on data row {np.flatnonzero(invalid)[0] + 1}.")
        clean[name] = clean[name].astype(object)
    return clean


def score(pipeline, frame: pd.DataFrame, threshold: float) -> pd.DataFrame:
    probabilities = pipeline.predict_proba(validate_features(frame))[:, 1]
    return pd.DataFrame({
        "row": np.arange(1, len(frame) + 1),
        "churn_score": probabilities,
        "decision": np.where(probabilities >= threshold, "Flag for review", "Below cutoff"),
    })


def explain(pipeline, family: str, raw_features: pd.DataFrame):
    """Return grouped TreeSHAP contributions and their additive score scale."""
    features = validate_features(raw_features)
    matrix = transform_features(pipeline, features)
    model = pipeline.named_steps["model"]
    expected = pipeline.predict_proba(features)[:, 1]
    if family == "xgboost":
        # Native TreeSHAP uses the same sparse representation as XGBoost inference.
        from xgboost import DMatrix

        contributions = model.get_booster().predict(DMatrix(matrix), pred_contribs=True)
        values, base = contributions[:, :-1], contributions[:, -1]
        reconstruction = expit(base + values.sum(axis=1))
        scale = "log-odds"
    elif family == "random_forest":
        from shap import TreeExplainer

        dense = matrix.toarray() if hasattr(matrix, "toarray") else matrix
        explainer = TreeExplainer(model)
        values = explainer.shap_values(dense)[:, :, 1]
        base = np.full(len(features), explainer.expected_value[1])
        reconstruction = base + values.sum(axis=1)
        scale = "probability"
    else:
        raise ValueError("TreeSHAP is available for the two tree ensembles.")
    np.testing.assert_allclose(reconstruction, expected, atol=2e-5)
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    groups = [next(name for name in FEATURES if label.split("__", 1)[1] == name
                   or label.split("__", 1)[1].startswith(name + "_")) for label in names]
    grouped = pd.DataFrame(values, columns=groups).T.groupby(level=0, sort=False).sum().T
    return grouped, base, scale
