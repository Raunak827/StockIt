# Stock Market Risk Classification

This project uses machine learning and time-series financial indicators to classify stocks into **Low Risk**, **Medium Risk**, and **High Risk** categories, forecast future volatility, and optimize portfolios using **Modern Portfolio Theory (MPT)** and **Value at Risk (VaR)**.

## Repository structure

```text
.
├── app.py                     # Interactive Streamlit financial risk dashboard
├── data/
│   ├── raw/                   # Original input data
│   └── processed/             # Cleaned, featured, and labeled datasets
├── docs/                      # Project synopsis and supporting documentation
├── notebooks/                 # Beginner-friendly analysis & modeling notebook
├── README.md
└── requirements.txt
```

## Workflow

The notebook in [`notebooks/stock_market_risk_classification.ipynb`](notebooks/stock_market_risk_classification.ipynb) performs these steps:

1. Loads, sorts, and cleans the raw stock data.
2. Calculates daily returns, 10-day simple moving average (`SMA_10`), 10-day rolling volatility, and 5-day momentum.
3. Defines risk categories using volatility thresholds.
4. Splits data chronologically (70% past training / 30% recent testing) to prevent data leakage.
5. Trains **Logistic Regression**, **Random Forest**, **XGBoost**, and **SVM** classifiers, plus **Random Forest** and **XGBoost** regressors.
6. Evaluates performance across market volatility conditions using Accuracy, Macro Precision/Recall/F1, MAE, and RMSE.
7. Generates all 8 required visualizations inline.
8. Runs portfolio optimization using **Modern Portfolio Theory (MPT)** and **Value at Risk (VaR)**.

## Getting started

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Run the Jupyter Notebook
Open and run [`stock_market_risk_classification.ipynb`](notebooks/stock_market_risk_classification.ipynb) from the `notebooks/` directory.

### Run the Interactive Dashboard
From the project root directory, run:

```bash
streamlit run app.py
```

The dashboard includes tabs for Stock Trends & Volume, Risk & Market EDA, Classification & Market Regimes, Volatility Forecasting, and Portfolio Optimization (MPT & VaR).

## Data

- Raw dataset: [`data/raw/stock_data_july_2025.csv`](data/raw/stock_data_july_2025.csv)
- Derived datasets: [`data/processed/`](data/processed/)

## Disclaimer

This project is for educational and research purposes only. Its classifications and predictions are not financial advice.
