# ChurnGuard

Telco customer churn classification and interpretation dashboard.

## Project structure

```text
src/churnguard/
    data/              Data loading and validation
    features/          Feature preparation and transformations
    training/          Model training and parameter selection
    evaluation/        Validation, metrics and model comparisons
    interpretation/    Model explanations
app/                   Prediction and dashboard interface
tests/
    unit/              Component tests
    integration/       Pipeline and application tests
notebooks/             Exploratory analysis and experiments
```

## Acquire the original dataset

Requires Python 3.11 or newer. No third-party runtime dependencies are needed
for acquisition. From this repository:

```powershell
$env:PYTHONPATH = 'src'
python -m churnguard.data.acquire --output-dir data/raw
python -m unittest discover -s tests/unit -p 'test_*.py'
```

The acquisition command downloads the IBM Telco dataset from a pinned source
commit, validates its 7,043 rows and 21 columns, and writes SHA-256 provenance
beside the unmodified CSV. Raw data remains local and excluded from Git. A
conflicting existing file is preserved, and a repeat run retains the original
retrieval timestamp. Blank TotalCharges for zero-tenure customers remain in the
raw copy; preprocessing must learn any imputation within training folds.

Acquisition is implemented. EDA, model training, evaluation, interpretation and
the prediction interface remain to be built; no model performance is claimed.
