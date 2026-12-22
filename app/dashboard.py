"""Run from the repository root with streamlit run app/dashboard.py."""
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from churnguard.data.dataset import features_and_target, load_dataset
from churnguard.features.preprocess import CATEGORICAL, NUMERIC
from churnguard.scoring import LABELS, explain, load_manifest, load_model, score

st.set_page_config(page_title="ChurnGuard", page_icon="📊", layout="wide")
st.title("ChurnGuard")
st.caption("Review telco accounts that score above the churn cutoff.")
directory = Path(os.environ.get("CHURNGUARD_MODEL_DIR", "models/final"))
raw_dir = Path(os.environ.get("CHURNGUARD_RAW_DIR", "data/raw"))


@st.cache_resource
def load_assets(model_dir, data_dir, build):
    manifest = load_manifest(model_dir)
    frame, digest = load_dataset(data_dir)
    if digest != manifest["dataset_sha256"]:
        raise ValueError("Dataset does not match the model release.")
    features, _ = features_and_target(frame)
    family = manifest["dashboard_model"]
    pipeline = load_model(model_dir, family, manifest)
    return manifest, features, pipeline


@st.cache_data
def global_importance(_pipeline, family, _sample, build):
    values, _, scale = explain(_pipeline, family, _sample)
    return values.abs().mean().nlargest(10), scale


try:
    manifest, features, pipeline = load_assets(
        directory, raw_dir, (directory / "results.json").stat().st_mtime_ns
    )
except (OSError, ValueError) as error:
    st.error(f"Could not load the final run. Run churnguard-final first. {error}")
    st.stop()

family = manifest["dashboard_model"]
cutoff = manifest["models"][family]["threshold"]
build = manifest["models"][family]["artifact_sha256"]
st.caption(f"Scoring model · {LABELS[family]}  |  Flag at {cutoff:.1%} or above")
single, batch, comparison, interpretation = st.tabs(
    ["Score customer", "Score CSV", "Compare models", "Global explanations"]
)
training = features.iloc[manifest["train_rows"]]
example = training.loc[training["TotalCharges"].notna()].iloc[0]
with single:
    st.subheader("Single customer")
    with st.form("score_customer"):
        columns = st.columns(3)
        customer = {}
        for index, name in enumerate((*NUMERIC, *CATEGORICAL)):
            with columns[index % len(columns)]:
                if name == "SeniorCitizen":
                    customer[name] = st.selectbox("SeniorCitizen", [0, 1], index=int(example[name]))
                elif name == "tenure":
                    customer[name] = st.number_input("Tenure in months", min_value=0, value=int(example[name]))
                elif name in NUMERIC:
                    customer[name] = st.number_input(name, min_value=0.0, value=float(example[name]))
                else:
                    options = sorted(training[name].unique().tolist())
                    customer[name] = st.selectbox(name, options, index=options.index(example[name]))
        submitted = st.form_submit_button("Score and explain", type="primary")
    if submitted:
        row = pd.DataFrame([customer])
        scored = score(pipeline, row, cutoff).iloc[0]
        left, right = st.columns(2)
        left.metric("Churn score", f"{scored.churn_score:.1%}")
        right.metric("Decision", scored.decision)
        values, base, scale = explain(pipeline, family, row)
        ranked = values.iloc[0].abs().nlargest(8).index
        display = values.iloc[0].loc[ranked].rename("Contribution")
        st.subheader("What moved the score?")
        st.caption(f"Baseline {base[0]:.3f} on the {scale} scale. Positive values push the score up. "
                   "All contributions combine with the baseline. These describe model behaviour.")
        st.bar_chart(display, horizontal=True, sort=False)

with batch:
    st.subheader("Batch scoring")
    st.download_button("Download example CSV", pd.DataFrame([example]).to_csv(index=False), "example.csv")
    uploaded = st.file_uploader("Customer data CSV", type="csv")
    if uploaded is not None:
        try:
            scored = score(pipeline, pd.read_csv(uploaded, keep_default_na=False), cutoff)
        except (ValueError, UnicodeError) as error:
            st.error(str(error))
        else:
            st.dataframe(scored, hide_index=True)
            st.download_button("Download scores", scored.to_csv(index=False), "churn-scores.csv")

with comparison:
    st.subheader("Held-out comparison")
    rows = []
    for name, measures in manifest["holdout"]["models"].items():
        tn, fp, fn, tp = sum(measures["confusion_matrix"], [])
        rows.append({"Model": LABELS[name], **{
            metric: round(measures[metric], 3) for metric in ("roc_auc", "precision", "recall", "f1")
        }, "True positives": tp, "False positives": fp, "False negatives": fn, "True negatives": tn})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(f"{manifest['holdout']['rows']:,} accounts. Model settings and cutoffs were fixed during validation.")

with interpretation:
    st.subheader("Which inputs most moved the model?")
    sample = training.sample(n=128, random_state=manifest["seed"])
    importance, scale = global_importance(pipeline, family, sample, build)
    st.bar_chart(importance.rename("Mean absolute contribution"), horizontal=True, sort=False)
    st.caption(f"Mean absolute grouped TreeSHAP on the {scale} scale across 128 training accounts.")
