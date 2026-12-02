# Financial Fraud Detection

A fraud scorer for mobile-money transactions. It's trained on 6.36M PaySim records, of which only 0.13% are fraud. It uses XGBoost with class weighting, a decision threshold chosen on cost, and one pipeline shared by training and serving.

[![tests](https://github.com/pramodganar/financial-fraud-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/pramodganar/financial-fraud-detection/actions/workflows/tests.yml)
[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://financial-fraud-detection-xqmssgyqc8vs3wpviqwkqx.streamlit.app/)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## Results

These numbers come from the held-out production set: the last ~1.36M transactions in time order. I didn't touch that set for training, model selection or threshold tuning, and scored it once at threshold 0.90.

| Metric | Value |
|---|---|
| PR-AUC | 0.963 |
| ROC-AUC | 0.976 |
| Precision | 0.998 |
| Recall | 0.957 (0.991 on scoreable transactions) |
| False alarms | 8 in 1.36M transactions |

![Precision-recall curve with the chosen threshold marked](reports/pr_curve_eval.png)

Most of the fraud it misses can't be scored in the first place. Of the 186 misses, 148 have a missing or non-scoreable transaction type. On the transactions the model can actually score, recall is 4,092 / 4,130 = 0.991. The breakdown is in [reports/error_analysis.md](reports/error_analysis.md).

## Problem

A mobile-money operator loses money to fraudulent transfers and cash-outs. Blocking a transaction isn't free either: it takes analyst time and can freeze a real customer's money, and investigators can only clear so many alerts a day. So the job is to rank transactions by fraud risk, catch as much fraud as possible, and keep the alert queue small.

With 0.13% fraud, a model that never flags anything is 99.87% accurate, which tells you nothing. I judged the model on PR-AUC and set it to run at a false-alarm rate the team could handle.

## Quick start

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt   # runtime: scoring, API and app

streamlit run streamlit_app.py    # interactive app
python app.py                     # REST API on http://127.0.0.1:5000
```

The trained model (`models/fraud_model.joblib`, ~1 MB) is in the repo, so you can score transactions right after cloning without the dataset or a retrain.

### API

`GET /health` returns the loaded threshold and feature count. `POST /predict` takes one record, a list, or `{"records": [...]}`:

```bash
curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d '{
  "type": "TRANSFER", "amount": 181000,
  "oldbalanceOrg": 181000, "newbalanceOrig": 0,
  "oldbalanceDest": 0, "newbalanceDest": 0
}'
# {"results": [{"fraud_probability": ..., "isFraud_pred": ...}]}
```

Input is checked before scoring. If a field is missing or an amount isn't a number, you get a `400` with the reason. I didn't want bad input quietly imputed.

## How it works

All cleaning and feature engineering lives in `src/pipeline.py`. Training, batch scoring, the API and the app all import it, and scoring stops with an error if the features don't match what the model was trained on. That's how I keep training and serving from drifting apart.

The features that matter most are balance-reconciliation errors. Fraud tends to empty the origin account, so `errorBalanceOrig` drops to about zero, and that alone almost identifies it.

For the imbalance I used `scale_pos_weight` instead of SMOTE. Resampling 6M rows is slow, and it distorts the probabilities I tune the threshold on.

The splits follow time rather than being shuffled, because the fraud rate isn't constant: it goes from 0.085% early in the data to 0.314% late.

Recall hardly moves across thresholds, so the threshold really decides how many false alarms you get. I picked 0.90 on the eval split and checked it once on the held-out set.

The model comparison (logistic regression, HistGradientBoosting, XGBoost on PR-AUC) and feature importance are in [reports/](reports/), and the full write-up is [reports/REPORT.md](reports/REPORT.md).

## Dataset

PaySim synthetic transaction log: 6,362,620 rows over 743 hourly steps (30 days). Fraud only shows up in `TRANSFER` and `CASH_OUT`. The dataset's own rule flag, `isFlaggedFraud`, fires 16 times and misses 8,197 of the 8,213 frauds.

The data came as the `fraud_detection` table in a `Classification.db` SQLite file, and I don't redistribute it here. To retrain, put the CSV export at `data/raw/fraud_detection.csv`, or drop `Classification.db` into `data/` and pass `--source sqlite`.

| Column | Meaning |
|---|---|
| `step` | Hour of the simulation (time order) |
| `type` | TRANSFER, CASH_OUT, PAYMENT, CASH_IN, DEBIT; missing on ~3.2% of rows |
| `amount` | Transaction amount |
| `oldbalanceOrg` / `newbalanceOrig` | Origin balance before / after |
| `oldbalanceDest` / `newbalanceDest` | Destination balance before / after |
| `nameOrig` / `nameDest` | Account IDs (not used as features) |
| `isFraud` | Target |

## Reproduce

```bash
pip install -r requirements-dev.txt   # adds training, reporting, notebook and test dependencies

python -m src.baseline          # dummy + logistic-regression baseline
python -m src.model_selection   # logistic regression vs HistGB vs XGBoost on PR-AUC
python -m src.eval_report       # threshold sweep + PR curve
python -m src.feature_importance
python -m src.train             # fit on 4M rows, save model + threshold
python -m src.production_eval   # score the held-out set once
python -m src.error_analysis    # profile the misses
```

## Project structure

```
src/pipeline.py        shared cleaning + feature engineering (train and serve)
src/train.py           fit and save the model artifact
src/predict.py         input validation + batch scoring
src/*.py               baseline, model selection, evaluation, error analysis
app.py                 Flask REST API
streamlit_app.py       Streamlit app
models/                trained model artifact
reports/               evaluation reports and figures
notebooks/eda.ipynb    exploratory analysis
tests/                 pytest suite
```

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest -q    # 15 tests, no dataset needed; CI runs them on every push
```

## Deployment

The demo runs on Streamlit Community Cloud from `streamlit_app.py`. Python is pinned to 3.11 in `.python-version`, and the cloud only installs `requirements.txt`, which is the slim runtime set.

## Limitations

PaySim is synthetic, and its balance-error signal is much cleaner than real money movement. These numbers won't carry over to real banking data, and I'm not claiming 0.998 precision on real fraud. What the project shows is the method: handling imbalance, validating in time order without leakage, choosing the threshold on cost, and keeping training and serving in sync.

The model leans heavily on one feature. Shuffling `errorBalanceOrig` costs about 0.93 of the PR-AUC, and the frauds it misses are the ones that don't empty the origin account.

The splits aren't grouped by account. I avoided account leakage by not using account IDs as features at all, not by keeping accounts apart across splits.

Eval and held-out metrics are different (precision 0.980 on eval, 0.998 held-out). That's expected, since the fraud rate changes over time.

## What I'd do next

- Add velocity, destination-account history and device features so the model doesn't depend on one signal
- Flag per transaction on expected value (`P(fraud) × amount > review cost`)
- Monitor drift (PSI on scores and features) and retrain on a schedule
- Show SHAP explanations for each decision in the investigator view

## License

[MIT](LICENSE)
