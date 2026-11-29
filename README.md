# ChurnGuard

A reproducible comparison of logistic regression and Random Forest for telco customer churn.

## Reproduce the checkpoint

Use Python 3.12.10 for the recorded environment. From the repository root in PowerShell:

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install .
.venv/Scripts/churnguard-acquire.exe
.venv/Scripts/churnguard-train.exe
.venv/Scripts/churnguard-evaluate.exe
.venv/Scripts/python.exe -m unittest discover -s tests/unit
.venv/Scripts/python.exe -m unittest discover -s tests/integration
```

Acquisition validates the pinned IBM dataset and writes the original CSV and its
SHA-256 provenance to `data/raw`. Training saves the deterministic 80/20
stratified partition and five training folds, training-only EDA, cross-validation
metrics, decision thresholds, and fitted pipelines to `models/checkpoint`.
The logistic regression baseline uses L2 regularization with C=1. The forest
uses 300 trees and selects its minimum leaf size by mean validation ROC-AUC.
Both models select an F1 threshold from out-of-fold training probabilities.
Preprocessing is fitted within each fold. The raw identifiers and churn label
are excluded from features.

Evaluation uses only the saved holdout with the frozen thresholds and models.
It writes ROC-AUC, precision, recall, F1, and confusion matrices to
`reports/checkpoint/heldout.json`. Confusion matrix rows are actual labels
and columns are predicted labels, both ordered as no churn and churn.
Use the evaluation command with trusted locally trained model files.

Training preserves existing runs. For a repeat use `churnguard-train
--output-dir models/repeat` and `churnguard-evaluate --training-dir models/repeat
--output reports/checkpoint/repeat.json`. Data, models and report outputs are
generated locally.
