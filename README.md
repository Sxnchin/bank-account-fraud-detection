# Bank Account Fraud Detection (BAF Base, NeurIPS 2022)

ITCS 3156 - Intro to Machine Learning, final project (UNC Charlotte).

A reproducible pipeline that detects fraudulent bank-account applications on the
Feedzai **Bank Account Fraud (BAF)** dataset, `Base.csv` variant (1M applications,
~1.1% fraud), evaluated with the paper's headline metric: **recall at 5% false-positive rate**.

## Repository layout

```
src/
  config.py           paths, random seed, column groups, split definition
  plot_style.py       shared figure styling
  preprocessing.py    reusable transforms (sentinels, one-hot, LR imputer + scaler)
  metrics.py          recall at 5% FPR, ROC-AUC, PR-AUC
  01_eda.py           exploratory data analysis
  02_preprocess.py    cleaning, temporal split, encoding -> data/*.parquet
  03_models.py        tune LR / LightGBM / random forest, imbalance comparison -> models/
  04_evaluate.py      (stage 4)
figures/              report-ready PNGs
results/              metrics tables (CSV) and written summaries (Markdown)
```

## Setup

1. Download the dataset from Kaggle:
   <https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022>
   and put `Base.csv` in the project root, in `data/`, or in
   `bank-account-fraud-dataset-neurips-2022/`, or set `BAF_DATA=/path/to/Base.csv`.
   The CSV is not committed (see `.gitignore`).
2. Create an environment (Python 3.14 tested; 3.11+ should work):

   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```

## How to run

Run the scripts in order from the project root:

```bash
python src/01_eda.py          # ~10 s: EDA figures + results/eda_summary.md
python src/02_preprocess.py   # ~10 s: writes data/{train,val,test}.parquet
python src/03_models.py       # ~2 min: tuning + final models in models/ (gitignored)
```

All randomness is seeded (`SEED = 42` in `src/config.py`).

## Data split

Temporal, no shuffling (matches the BAF paper):

| Split | Months | Purpose |
|---|---|---|
| train | 0-4 | fit models during hyper-parameter tuning |
| validation | 5 | choose hyper-parameters |
| test | 6-7 | final evaluation, used once |

Final models are refit on months 0-5 before scoring the test months.

## Results

- `results/eda_summary.md`: EDA findings
- `results/preprocessing_summary.md`: every preprocessing decision and why
- `results/models_summary.md`: model rationale, tuning and imbalance-handling results (validation month)
