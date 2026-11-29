"""Build preprocessing that learns its statistics from the pipeline's fit data."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churnguard.data.acquire import COLUMNS

NUMERIC = ("SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges")
CATEGORICAL = tuple(
    column for column in COLUMNS if column not in (*NUMERIC, "customerID", "Churn")
)


def build_preprocessor(*, scale: bool) -> ColumnTransformer:
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))

    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), list(NUMERIC)),
        ("categorical", categorical, list(CATEGORICAL)),
    ])
