# Bank Account Fraud Detection

Final project for ITCS 3156 (Intro to Machine Learning), UNC Charlotte.

Predicting fraudulent bank-account applications on the Base variant of Feedzai's
[Bank Account Fraud dataset](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022)
(NeurIPS 2022): one million applications over eight months, about 1.1% of them fraud.
Models are trained on the first six months and tested on the last two, and scored by
recall at a 5% false-positive rate, the main metric in the dataset's paper.

## Results

Test months 6-7:

| Model | Recall @ 5% FPR (95% CI) | ROC-AUC | PR-AUC |
|---|---|---:|---:|
| Logistic regression | 0.507 (0.488-0.524) | 0.883 | 0.165 |
| LightGBM | 0.538 (0.519-0.558) | 0.892 | 0.193 |
| Random forest | 0.517 (0.499-0.536) | 0.880 | 0.158 |

For comparison, the paper's 100 LightGBM runs on the same split range from 0.448 to 0.558,
with a median of 0.529.

A few things stood out:

- Missing values are informative. Fraud is 4.6x more common when the previous-address
  field is missing, so the pipeline keeps missing-value flags instead of just imputing.
- The rolling-count features (`velocity_*`, `zip_count_4w`) shift a lot between training
  and test months, but LightGBM barely relies on them; dropping them or ranking them
  within each month didn't help.
- A threshold set for 5% FPR on month 6 only gives 4.3% FPR on month 7, so in practice
  it would need re-tuning every month.
- All three models flag legitimate applicants aged 50+ about three times as often as
  younger ones (FPR ratio 0.29-0.34), matching what the paper reports.

## Running it

Download `Base.csv` from Kaggle and put it in the project root, in `data/`, or in the
unzipped `bank-account-fraud-dataset-neurips-2022/` folder (or set `BAF_DATA` to its path).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/01_eda.py
python src/02_preprocess.py
python src/03_models.py
python src/04_evaluate.py
```

The full run takes about five minutes on a laptop. Seeds are fixed, so the numbers
above should reproduce exactly (tested on Python 3.14).

## Layout

```
src/
  01_eda.py           exploratory analysis
  02_preprocess.py    missing values, month-based split, encoding, drift check
  03_models.py        tuning on month 5, imbalance comparison, final models
  04_evaluate.py      test metrics, fairness, paper comparison, drift experiment
  config.py           paths, seed, column groups, split
  preprocessing.py    shared transforms
  metrics.py          recall at fixed FPR
  plot_style.py       figure style
figures/              all plots
results/              CSV tables behind the plots
```

## Reference

Jesus, S., Pombal, J., Alves, D., Cruz, A., Saleiro, P., Ribeiro, R. P., Gama, J., & Bizarro, P. (2022).
Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML Evaluation.
*Advances in Neural Information Processing Systems* (NeurIPS 2022). arXiv:2211.13358.
