"""Run from the repository root with streamlit run app/dashboard.py."""
import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from retention import show_retention

from churnguard.data.dataset import features_and_target, load_dataset
from churnguard.features.preprocess import CATEGORICAL, NUMERIC
from churnguard.scoring import LABELS, explain, load_manifest, load_model, score

st.set_page_config(page_title="ChurnGuard", page_icon=":material/shield:", layout="wide")
st.html("""
<style>
[data-testid="stMainBlockContainer"] {max-width:1260px;padding-top:4rem;padding-bottom:2rem}
[data-testid="stHeader"] {background:transparent}
[data-testid="stForm"] {border-radius:18px;padding:1.3rem}
button[data-baseweb="tab"] p {font-weight:600}
.stTabs [data-baseweb="tab-list"] {gap:1.6rem;overflow-x:auto}
.stTabs [data-baseweb="tab-highlight"] {background:#10a798}
.stTabs [aria-selected="true"] p {color:light-dark(#00796e,#53d6c4)}
.stTabs [data-baseweb="tab-panel"] {padding-top:20px}
[data-testid="stBaseButton-primaryFormSubmit"] {background:#06796f;border-color:#06796f;color:white}
.brand,.summary {display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap}
.brand {padding-bottom:8px}
.wordmark {font-size:30px;font-weight:770;letter-spacing:-1.3px}
.wordmark span {color:light-dark(#00796e,#53d6c4)}
.model {font-size:14px;font-weight:600}
.summary {color:#fff;background:linear-gradient(112deg,#0b2935,#09565b);border-radius:18px;padding:20px 26px}
.summary strong {display:block;font-size:32px;line-height:1.25;letter-spacing:-.7px}
.summary small {color:#b9e6e3;font-size:14px}
.track {height:9px;background:#ffffff40;border-radius:9px;margin:13px 0;position:relative}
.track i {display:block;height:100%;border-radius:9px;background:#64ddca}
.track b {position:absolute;top:-5px;width:2px;height:19px;background:white}
.bars {display:grid;grid-template-columns:minmax(110px,1fr) 2fr 64px;gap:11px 10px;
       align-items:center;font-size:14px;font-variant-numeric:tabular-nums}
.rail {background:rgba(130,150,160,.12);border-radius:4px;position:relative;height:15px}
.rail i {position:absolute;height:100%;border-radius:4px}
.rail.signed:before {content:"";position:absolute;left:50%;height:150%;top:-25%;border-left:1px solid #909ba2}
.bars strong {text-align:right}
@media(max-width:660px){.summary strong{font-size:23px}.bars{font-size:12px;gap:10px 5px}}
</style>
""")

directory = Path(os.environ.get("CHURNGUARD_MODEL_DIR", "models/final"))
raw_dir = Path(os.environ.get("CHURNGUARD_RAW_DIR", "data/raw"))


@st.cache_resource
def load_assets(model_dir, data_dir, build):
    manifest = load_manifest(model_dir)
    frame, digest = load_dataset(data_dir)
    if digest != manifest["dataset_sha256"]:
        raise ValueError("Dataset does not match the model release.")
    features, target = features_and_target(frame)
    family = manifest["dashboard_model"]
    pipeline = load_model(model_dir, family, manifest)
    return manifest, features, target, pipeline


@st.cache_data
def global_importance(_pipeline, family, _sample, build):
    values, _, scale = explain(_pipeline, family, _sample)
    return values.abs().mean().nlargest(10), scale


try:
    manifest, features, target, pipeline = load_assets(
        directory, raw_dir, (directory / "results.json").stat().st_mtime_ns
    )
except (OSError, ValueError) as error:
    st.error(f"Could not load the final run. Run churnguard-final first. {error}")
    st.stop()

family = manifest["dashboard_model"]
cutoff = manifest["models"][family]["threshold"]
build = manifest["models"][family]["artifact_sha256"]
training = features.iloc[manifest["train_rows"]]
example = training.loc[training["TotalCharges"].notna()].iloc[0]
st.html(f"""
<div class="brand"><div class="wordmark">Churn<span>Guard</span></div>
<div class="model">Customer scoring &middot; {LABELS[family]} &nbsp; / &nbsp; Cutoff {cutoff:.1%}</div></div>
""")


def field_label(name):
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).capitalize().replace(" tv", " TV")


def bars(series, signed=False):
    """Plot named model contributions with exact values and a shared scale."""
    maximum = max(series.abs().max(), 1e-9)
    rows = []
    for name, value in series.items():
        width = abs(value) / maximum * (50 if signed else 100)
        start = (50 - width if value < 0 else 50) if signed else 0
        color = "#df8248" if signed and value > 0 else "#14a999"
        number = f"{value:+.3f}" if signed else f"{value:.3f}"
        rows.append(
            f'<span>{field_label(name)}</span><div class="rail {"signed" if signed else ""}">'
            f'<i style="left:{start}%;width:{width}%;background:{color}"></i></div>'
            f'<strong>{number}</strong>'
        )
    st.html('<div class="bars">' + "".join(rows) + "</div>")


def customer_input(name):
    if name == "SeniorCitizen":
        return st.selectbox("Senior citizen", [0, 1], index=int(example[name]),
                            format_func=lambda value: "Yes" if value else "No")
    if name == "tenure":
        return st.number_input("Tenure in months", min_value=0, value=int(example[name]))
    if name in NUMERIC:
        return st.number_input(field_label(name), min_value=0.0, value=float(example[name]))
    options = sorted(training[name].unique().tolist())
    return st.selectbox(field_label(name), options, index=options.index(example[name]))


single, retention, batch, comparison, interpretation = st.tabs(
    ["Score customer", "Retention Simulator", "Score CSV", "Compare models", "Global explanations"]
)
with single:
    profile, results = st.columns([1, 1.08], gap="large")
    with profile, st.form("score_customer"):
        st.subheader("Customer profile")
        customer = {}
        primary = ("Contract", "tenure", "MonthlyCharges", "TotalCharges",
                   "InternetService", "PaymentMethod")
        columns = st.columns(2)
        for index, name in enumerate(primary):
            with columns[index % 2]:
                customer[name] = customer_input(name)
        with st.expander("Personal details and services"):
            columns = st.columns(2)
            remaining = [name for name in (*NUMERIC, *CATEGORICAL) if name not in primary]
            for index, name in enumerate(remaining):
                with columns[index % 2]:
                    customer[name] = customer_input(name)
        submitted = st.form_submit_button("Score and explain", type="primary", width="stretch")
        st.caption("Start with the sample account or edit its details, then score to update the result.")
    if submitted or "scored_customer" not in st.session_state:
        st.session_state.scored_customer = customer
    with results:
        row = pd.DataFrame([st.session_state.scored_customer])
        scored = score(pipeline, row, cutoff).iloc[0]
        risk = scored.churn_score
        st.html(f"""
        <div class="summary">
          <div><small>Churn score</small><strong>{risk:.1%}</strong></div>
          <div><small>Decision</small><strong>{scored.decision}</strong></div>
          <div style="width:100%"><div class="track"><i style="width:{risk:.6%}"></i>
          <b style="left:{cutoff:.6%}"></b></div>
          <small>Review cutoff {cutoff:.1%} &nbsp; / &nbsp; Last scored profile</small></div>
        </div>
        """)
        values, base, scale = explain(pipeline, family, row)
        ranked = values.iloc[0].abs().nlargest(8).index
        st.subheader("What moved the score?")
        st.caption(f"Green lowers the score. Orange raises it. SHAP values in {scale}.")
        bars(values.iloc[0].loc[ranked], signed=True)
        st.caption(f"Eight largest contributions shown. The full calculation starts at {base[0]:.3f}.")

with retention:
    show_retention(directory, manifest, features, target)

with batch:
    st.subheader("Score a customer list")
    st.caption("Use the example file for column names. Results follow the original row order.")
    st.download_button("Download example CSV", pd.DataFrame([example]).to_csv(index=False), "example.csv")
    uploaded = st.file_uploader("Customer data CSV", type="csv")
    if uploaded is not None:
        try:
            scored = score(pipeline, pd.read_csv(uploaded, keep_default_na=False), cutoff)
        except (ValueError, UnicodeError) as error:
            st.error(str(error))
        else:
            count = len(scored)
            flagged = int(scored["decision"].eq("Flag for review").sum())
            st.html(f"""
            <div class="summary">
              <div><small>Accounts scored</small><strong>{count:,}</strong></div>
              <div><small>Flagged for review</small><strong>{flagged:,}</strong></div>
              <div><small>Below cutoff</small><strong>{count - flagged:,}</strong></div>
            </div>
            """)
            st.dataframe(scored, hide_index=True, column_config={
                "row": "Row", "churn_score": st.column_config.ProgressColumn(
                    "Churn score", min_value=0, max_value=1, format="percent"),
                "decision": "Decision",
            })
            st.download_button("Download scores", scored.to_csv(index=False), "churn-scores.csv")

with comparison:
    holdout = manifest["holdout"]
    st.subheader("How did each model perform?")
    st.caption(f"{holdout['rows']:,} held-out accounts including {holdout['churn_count']} churners. "
               "Each model uses its own validation cutoff.")
    cards = st.columns(len(holdout["models"]))
    rows = []
    for card, (name, measures) in zip(cards, holdout["models"].items()):
        (tn, fp), (fn, tp) = measures["confusion_matrix"]
        with card, st.container(border=True):
            st.subheader(LABELS[name])
            st.caption("Dashboard model" if name == family else "Comparison model")
            st.metric("Churners identified", f"{tp} of {holdout['churn_count']}")
            st.progress(measures["recall"])
            st.write(f"**{fp}** false flags · **{fn}** missed churners")
        rows.append({"Model": LABELS[name], "Cutoff": round(manifest["models"][name]["threshold"], 3),
                     "ROC-AUC": round(measures["roc_auc"], 3), "Precision": round(measures["precision"], 3),
                     "Recall": round(measures["recall"], 3), "F1": round(measures["f1"], 3),
                     "True negatives": tn})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Recall measures how many churners were found. Precision measures how many flagged accounts churned.")

with interpretation:
    st.subheader("Which inputs shaped the predictions?")
    sample = training.sample(n=128, random_state=manifest["seed"])
    importance, scale = global_importance(pipeline, family, sample, build)
    st.caption(f"Average absolute SHAP contribution in {scale} across 128 training accounts.")
    chart, reading = st.columns([2, 1], gap="large")
    with chart:
        bars(importance)
    with reading, st.container(border=True):
        st.subheader("Reading the chart")
        st.write(f"**{field_label(importance.index[0])}** had the largest average impact in this sample.")
        st.write("Longer bars mean larger changes in either direction. Open Score customer to see "
                 "which inputs raised or lowered one account’s score.")
        st.caption("These associations describe the model. They cannot establish what caused a customer to leave.")
