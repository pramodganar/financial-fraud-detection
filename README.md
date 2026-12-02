# Financial Fraud Detection

XGBoost fraud scorer for mobile-money transactions, trained on 6.36M PaySim records where only 0.13% are fraud. It uses class weighting, a cost-aware decision threshold and one shared pipeline for training and serving.

[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://financial-fraud-detection-xqmssgyqc8vs3wpviqwkqx.streamlit.app/)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## Results

Scored once on the held-out production set: the final ~1.36M transactions in time order, never used for training, model selection or threshold tuning. Threshold 0.90.

| Metric | Value |
|---|---|
| PR-AUC | **0.963** |
| ROC-AUC | 0.976 |
| Precision | **0.998** |
| Recall | 0.957 (**0.991** on scoreable transactions) |
| False alarms | **8 in 1.36M** transactions |

![Precision-recall curve with the chosen threshold marked](reports/pr_curve_eval.png)

Most of the missed fraud can't be scored at all: 148 of the 186 misses have a missing or non-scoreable transaction type. On transactions the model can score, recall is 4,092 / 4,130 = 0.991. See [reports/error_analysis.md](reports/error_analysis.md).

## Problem

A mobile-money operator loses money to fraudulent transfers and cash-outs. Blocking a transaction costs analyst time and can freeze a legitimate customer's funds, and investigators can only clear a limited number of alerts a day. The goal is to rank transactions by fraud risk so the operator catches as much fraud as possible while keeping the alert queue small.

At 0.13% fraud, a model that never flags anything is 99.87% accurate, so accuracy is useless here. The model is judged on PR-AUC and run at a false-alarm rate the team can absorb.

## Quick start

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt   # runtime: scoring, API and app

streamlit run streamlit_app.py    # interactive app
python app.py                     # REST API on http://127.0.0.1:5000
```

The trained model (`models/fraud_model.joblib`, ~1 MB) is committed, so scoring works straight after cloning, without the dataset or a retrain.

### API

`GET /health` returns the loaded threshold and feature count. `POST /predict` accepts one record, a list, or `{"records": [...]}`:

```bash
curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d '{
  "type": "TRANSFER", "amount": 181000,
  "oldbalanceOrg": 181000, "newbalanceOrig": 0,
  "oldbalanceDest": 0, "newbalanceDest": 0
}'
# {"results": [{"fraud_probability": ..., "isFraud_pred": ...}]}
```

Input is validated before scoring. A missing field or a non-numeric amount returns `400` with the reason, rather than being imputed without warning.

## How it works

- **One shared pipeline.** `src/pipeline.py` does all cleaning and feature engineering. Training, batch scoring, the API and the app all import it, and scoring fails if the features it produces differ from the ones the model was trained on.
- **Balance-reconciliation features.** Fraud empties the origin account, so the reconciliation error `errorBalanceOrig` collapses to about zero and almost identifies it.
- **Class weighting, not SMOTE.** `scale_pos_weight` handles the imbalance. Resampling 6M rows is wasteful and distorts the probabilities the threshold is tuned on.
- **Time-ordered validation.** The fraud rate rises from 0.085% early in the data to 0.314% late, so the splits follow time rather than being shuffled.
- **Threshold chosen as a cost decision.** Recall barely changes across thresholds, so the threshold (0.90) sets the false-alarm volume. It was chosen on the eval split and checked once on the held-out set.

Model comparison (logistic regression, HistGradientBoosting, XGBoost on PR-AUC) and feature importance are in [reports/](reports/). The full write-up is [reports/REPORT.md](reports/REPORT.md).

## Dataset

PaySim synthetic transaction log, 6,362,620 rows over 743 hourly steps (30 days). Fraud occurs only in `TRANSFER` and `CASH_OUT`. The built-in rule flag `isFlaggedFraud` fires 16 times and misses 8,197 of 8,213 frauds.

The data is supplied as the `fraud_detection` table in a `Classification.db` SQLite file. It is not redistributed here. To retrain, put the CSV export at `data/raw/fraud_detection.csv`, or place `Classification.db` in `data/` and pass `--source sqlite`.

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
python -m pytest -q    # 15 tests, no dataset needed
```

## Deployment

The live demo runs on Streamlit Community Cloud from `streamlit_app.py`. Python is pinned to 3.11 in `.python-version`, and the cloud installs only `requirements.txt`, the slim runtime set.

## Limitations

- **Synthetic data.** PaySim's balance-error signal is cleaner than real money movement, so these metrics would not carry over to real banking data. The project demonstrates the method: imbalance handling, leakage-safe time-ordered validation, cost-based thresholding and train/serve parity. It does not claim 0.998 precision on real fraud.
- **One feature dominates.** Shuffling `errorBalanceOrig` costs about 0.93 of the PR-AUC. Frauds that don't empty the origin account are the ones it misses.
- **Splits aren't grouped by account.** Account leakage is avoided by using no account-ID features at all, not by keeping accounts apart across splits.
- **Eval and held-out metrics differ.** The fraud rate isn't constant over time, so they legitimately differ (eval precision 0.980, held-out 0.998).

## Next steps

- Velocity, destination-account history and device features, to reduce reliance on one feature
- Per-transaction expected-value threshold (flag when `P(fraud) × amount > review cost`)
- Drift monitoring (PSI on scores and features) with scheduled retraining
- SHAP explanations for each decision in the investigator view

## License

[MIT](LICENSE)
