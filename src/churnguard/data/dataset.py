"""Read and verify the original dataset before building features."""
import hashlib
import io
import json
from pathlib import Path

import pandas as pd

from churnguard.data.acquire import SOURCE_URL, validate_csv


def load_dataset(raw_dir: Path) -> tuple[pd.DataFrame, str]:
    provenance = json.loads((raw_dir / "provenance.json").read_text(encoding="utf-8"))
    dataset = raw_dir / "Telco-Customer-Churn.csv"
    content = dataset.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if provenance.get("sha256") != digest or provenance.get("source_url") != SOURCE_URL:
        raise ValueError("Dataset does not match the acquisition provenance.")
    validate_csv(content)
    frame = pd.read_csv(io.BytesIO(content), keep_default_na=False)
    frame["TotalCharges"] = pd.to_numeric(
        frame["TotalCharges"].str.strip().replace("", None), errors="raise"
    )
    return frame, digest


def features_and_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return frame.drop(columns=["Churn", "customerID"]), frame["Churn"].eq("Yes").astype(int)
