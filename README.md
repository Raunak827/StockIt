# StockIt – Stock Market Risk & Volatility Analysis

[Open the live dashboard](https://stockit-risk.streamlit.app/)

StockIt uses the latest 10 daily returns for each stock to estimate annualized volatility. It predicts the next observation’s volatility and risk category, then compares those predictions with what happened. The Streamlit dashboard also lets you inspect individual stocks and simulate portfolio allocations.

## Dashboard

![Market overview with sector moves and a market-cap weighted stock map](docs/screenshots/market.png)

![Forecast comparison and predicted versus observed volatility](docs/screenshots/forecast.png)

## Model performance

The default split uses the first 70% of eligible feature dates to set the cutoff. Training requires a **target date before July 10, 2025**. Testing uses feature dates from July 10 through July 22, with targets through July 23. This excludes 82 rows whose features fall on July 9 and whose targets fall on July 10, leaving 2,296 training rows and 1,066 test rows.

### Next-day risk classification

The 33rd and 67th percentiles of training target volatility define the low, medium and high risk bands. Precision, recall and F1 are macro averages, giving each class equal weight. Higher scores are better.

| Model | Accuracy (%) | Macro Precision (%) | Macro Recall (%) | Macro F1 (%) |
|---|---:|---:|---:|---:|
| Logistic Regression | 85.65 | 85.95 | 86.36 | 86.14 |
| XGBoost | 84.99 | 85.38 | 85.59 | 85.48 |
| Random Forest | 84.99 | 85.36 | 85.60 | 85.47 |
| SVM (RBF) | 81.80 | 82.40 | 82.45 | 82.43 |

### Next-day volatility

Persistence carries forward the current 10-day volatility for each ticker. Consecutive windows share nine returns, so this simple forecast is a useful benchmark. Errors are in annualized volatility units, where 0.01 is one percentage point. Lower scores are better.

| Model | MAE | RMSE |
|---|---:|---:|
| Persistence | 0.04981 | 0.07473 |
| Random Forest Regressor | 0.05331 | 0.07474 |
| XGBoost Regressor | 0.05416 | 0.07527 |

Persistence had the lowest MAE and narrowly beat Random Forest on RMSE. These results describe one short holdout period. The dashboard ranks models on that same period, so its top score is not an independent estimate of future performance.

## Run locally

From the repository root, use Python 3.12 and create a virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. Open [localhost:8501](http://localhost:8501) and keep the training slider at 70% to match the tables. Sector filters affect the views. Models train on all tickers.

## Reproduce the notebook

The [analysis notebook](notebooks/stock_market_risk_classification.ipynb) reads the bundled CSV and rewrites the three derived CSVs in [data/processed](data/processed/). Run these commands in the activated environment from the project root.

```bash
python -m pip install nbconvert==7.18.0 ipykernel==7.4.0
python -m unittest discover -s tests
cd notebooks
python -m nbconvert --to notebook --execute stock_market_risk_classification.ipynb --output reproduced.ipynb --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=600
```

Open `notebooks/reproduced.ipynb` in a notebook viewer. Check the split in step 4 and the tables in steps 5 and 6. The remaining steps evaluate results by risk band, draw eight charts and simulate portfolios. The models and portfolio simulation use seed 42. Use XGBoost to reproduce the reported scores. The gradient boosting fallback produces different results.

## Data and usage

Kshitij Saini’s [Stock Market Dataset for August 2025 on Kaggle](https://www.kaggle.com/datasets/kshitijsaini121/stock-market-prediction-for-july-2025-dataset) contains [stock_data_july_2025.csv](data/raw/stock_data_july_2025.csv). The bundled file matches version 1 byte for byte. It contains 4,346 rows for 82 tickers from June 1 through July 23, 2025, including weekends. “Next day” means the next recorded observation for that ticker. The analysis uses a 252-session annualization convention.

Kaggle lists the dataset under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). You can copy, modify and redistribute the data, including commercially, without requesting permission or providing attribution. CC0 provides no warranty and leaves other rights such as trademarks and privacy rights unaffected.

## Code guide

- [app.py](app.py) renders the Streamlit dashboard.
- [stock_data.py](stock_data.py) loads the data and computes returns, moving averages, volatility, momentum and RSI.
- [models.py](models.py) splits observations, fits preprocessing on training rows, trains the models and scores forecasts.
- [market.py](market.py) builds the market map and formats chart labels.
- [portfolio.py](portfolio.py) simulates portfolio allocations and displays historical risk.
- [tests](tests/) checks the date boundary and persistence scores.

StockIt is an educational project. Its forecasts and portfolio simulations are not investment advice.
