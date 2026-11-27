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
  01_eda.py           exploratory data analysis
  02_preprocess.py    (stage 2)
  03_models.py        (stage 3)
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
python src/01_eda.py
```

All randomness is seeded (`SEED = 42` in `src/config.py`).

## Results

See `results/eda_summary.md` (more to come).
