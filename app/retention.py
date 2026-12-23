"""Interactive historical review capacity simulation."""
import altair as alt
import streamlit as st

from churnguard.evaluation.retention import retention_curves
from churnguard.scoring import LABELS


@st.cache_data(show_spinner="Ranking the held-out accounts…")
def cached_curves(directory, manifest, _features, _target):
    return retention_curves(directory, manifest, _features, _target)


def gains_chart(curves, model, capacity, total):
    palette = {"logistic_regression": "#9470d5", "random_forest": "#4684c8", "xgboost": "#079b88"}
    base = alt.Chart(curves).encode(
        x=alt.X("reviews:Q", title="Accounts reviewed", scale=alt.Scale(domain=[0, len(curves) - 1]),
                axis=alt.Axis(tickCount=5, format=",d"))
    )
    layers = []
    for key in ["random", *(name for name in LABELS if name != model), model]:
        line = base.transform_calculate(share=f"datum.{key} / {total}").mark_line(
            color=palette.get(key, "#89939d"), strokeWidth=3 if key == model else 1.8,
            strokeDash=[6, 5] if key == "random" else [1, 0],
        ).encode(y=alt.Y("share:Q", title="Churners captured", axis=alt.Axis(format=".0%"),
                         scale=alt.Scale(domain=[0, 1])))
        layers.append(line)
    point = base.transform_filter(alt.datum.reviews == capacity)
    layers.append(point.mark_rule(color="#df8248", strokeWidth=1.5))
    layers.append(point.transform_calculate(share=f"datum.{model} / {total}").mark_circle(
        size=120, color=palette[model], stroke="white", opacity=1
    ).encode(y="share:Q"))
    tooltip = [alt.Tooltip("reviews:Q", title="Reviews", format=",d")]
    tooltip.extend(alt.Tooltip(f"{key}:Q", title=label) for key, label in LABELS.items())
    tooltip.append(alt.Tooltip("random:Q", title="Random (expected)", format=".1f"))
    layers.append(base.mark_rule(opacity=0, strokeWidth=3).encode(tooltip=tooltip))
    legend = " &nbsp; ".join(
        f'<span style="color:{palette[name]}">●</span> {label}' for name, label in LABELS.items()
    )
    st.html(f'<div style="font-size:13px">{legend} &nbsp; ┄ Random</div>')
    st.altair_chart(alt.layer(*layers).properties(height=245), width="stretch")


@st.fragment
def simulator(curves, default_model):
    count = len(curves) - 1
    st.subheader("How many customers can your team review?")
    st.caption(f"Historical simulation on {count:,} held-out accounts. Each model ranks accounts "
               "by score and takes the top group, independent of the scoring cutoff.")
    choice, slider = st.columns([1, 2])
    model = choice.selectbox("Ranking model", list(LABELS), format_func=LABELS.get,
                             index=list(LABELS).index(default_model))
    capacity = slider.slider("Review capacity", 1, count, min(200, count))
    total = int(curves[model].iat[-1])
    hits = int(curves[model].iat[capacity])
    expected = curves["random"].iat[capacity]
    precision = hits / capacity
    recall = hits / total
    st.html(f"""
    <div class="summary">
      <div><small>Churners identified</small><strong>{hits:,}</strong></div>
      <div><small>Precision</small><strong>{precision:.1%}</strong></div>
      <div><small>Churners captured</small><strong>{recall:.1%}</strong></div>
      <div><small>Lift over random</small><strong>{hits / expected:.2f}×</strong></div>
    </div>
    """)
    chart, breakdown = st.columns([2.2, 1], gap="medium")
    with chart:
        st.subheader("Cumulative gains")
        gains_chart(curves, model, capacity, total)
    with breakdown, st.container(border=True):
        st.subheader("Review breakdown")
        st.write(f"**{hits:,}** churners identified")
        st.write(f"**{capacity - hits:,}** false flags")
        st.markdown(f":orange[**{total - hits:,}** missed churners]")
        st.divider()
        difference = hits - expected
        direction = "more" if difference > 0 else "fewer"
        comparison = (f"About **{abs(difference):.1f} {direction}** than random selection "
                      f"({expected:.1f} expected).")
        if abs(difference) < 0.05:
            comparison = "This matches random selection to one decimal place."
        st.write(f"Reviewing **{capacity / count:.1%}** of accounts finds **{recall:.1%}** "
                 f"of churners. {comparison}")
    with st.expander("How are these metrics calculated?"):
        st.markdown(f"""
        **Precision** divides the {hits:,} churners found by {capacity:,} reviews.
        **Recall** divides the same count by all {total:,} churners.

        **Random selection** would find {capacity:,} × {total:,} / {count:,} = {expected:.1f}
        churners on average. **Lift** divides the observed count by that expectation.

        Tied scores follow the saved holdout order. The outcomes show who churned historically.
        Estimating how many people a call would retain requires intervention data.
        """)


def show_retention(directory, manifest, features, target):
    try:
        curves = cached_curves(directory, manifest, features, target)
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Could not load the historical comparison. Check the final model files. {error}")
        return
    simulator(curves, manifest["dashboard_model"])
