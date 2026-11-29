"""Generate checkpoint EDA from the training partition."""
import json
from pathlib import Path

import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from churnguard.features.preprocess import NUMERIC


def write_eda(features: pd.DataFrame, target: pd.Series, output: Path) -> None:
    contract = target.groupby(features["Contract"]).agg(["size", "mean"]).sort_index()
    contract = contract.rename(columns={"size": "count", "mean": "churn_rate"})
    counts = target.value_counts().sort_index()
    summary = {
        "rows": len(features),
        "target_counts": {"no_churn": int(counts[0]), "churn": int(counts[1])},
        "churn_rate": float(target.mean()),
        "missing_values": {k: int(v) for k, v in features.isna().sum().items()},
        "numeric": features[list(NUMERIC)].describe().to_dict(),
        "contract": contract.reset_index().to_dict(orient="records"),
    }
    (output / "eda.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    figure = Figure(figsize=(9, 6), layout="constrained")
    FigureCanvasAgg(figure)
    for ax, column in zip(figure.subplots(2, 2).flat, NUMERIC):
        values = features[column].dropna()
        ax.hist(values, bins=2 if column == "SeniorCitizen" else 24, color="#16766b")
        ax.set(xlabel=column, ylabel="Customers")
        if column == "SeniorCitizen":
            ax.set_xticks([0, 1])
    figure.savefig(output / "training-distributions.png", dpi=140)

    figure = Figure(figsize=(7, 3.2), layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    bars = ax.barh(contract.index, contract["churn_rate"], color="#16766b")
    ax.bar_label(bars, [
        f"{row.churn_rate:.1%} (n={row.count})" for row in contract.itertuples()
    ], padding=5)
    ax.set(xlabel="Training churn proportion", xlim=(0, max(contract["churn_rate"]) + .22))
    figure.savefig(output / "training-churn-by-contract.png", dpi=140)
