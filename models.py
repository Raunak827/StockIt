import numpy as np
import pandas as pd
import streamlit as st

from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from stock_data import load_stock_data

# Use XGBoost if installed; otherwise fall back to Scikit-learn Gradient Boosting
try:
    from xgboost import XGBClassifier, XGBRegressor

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

PERSISTENCE = "Persistence"
# Core features listed in the project specification (§26.4 & §26.5)
FEATURE_NUM_COLS = [
    "Open Price",
    "High Price",
    "Low Price",
    "Close Price",
    "Volume Traded",
    "Daily_Return",
    "SMA_10",
    "Rolling_Volatility_10",
    "Momentum_5",
    "Market Cap",
    "PE Ratio",
]


def split_forecasts(data: pd.DataFrame, train_ratio: float = 0.70):
    """Keep each ticker's feature and next observation on the same side of the cutoff."""
    df_ts = data.sort_values(["Ticker", "Date"]).copy()
    # Predict NEXT-DAY volatility so today's features never leak tomorrow's target
    df_ts["Target_Date"] = df_ts.groupby("Ticker")["Date"].shift(-1)
    df_ts["Target_Volatility"] = df_ts.groupby("Ticker")["Rolling_Volatility_10"].shift(-1)
    df_ts = df_ts.dropna(subset=["Target_Volatility"]).reset_index(drop=True)

    # Chronological cutoff date
    unique_dates = np.sort(df_ts["Date"].unique())
    split_idx = min(max(int(len(unique_dates) * train_ratio), 1), len(unique_dates) - 1)
    split_date = pd.Timestamp(unique_dates[split_idx])

    train_df = df_ts[df_ts["Target_Date"] < split_date].copy()
    test_df = df_ts[df_ts["Date"] >= split_date].copy()

    return train_df, test_df, split_date


@st.cache_resource(show_spinner="Training ML models on chronological split...")
def train_models(train_ratio: float = 0.70) -> dict:
    """Split data chronologically (past -> train, recent -> test) and train all models."""
    train_df, test_df, split_date = split_forecasts(load_stock_data(), train_ratio)

    # Compute risk thresholds strictly on training data
    low_thresh = train_df["Target_Volatility"].quantile(0.33)
    high_thresh = train_df["Target_Volatility"].quantile(0.67)
    risk_to_id = {"Low Risk": 0, "Medium Risk": 1, "High Risk": 2}

    for subset in (train_df, test_df):
        subset["Target_Risk_Label"] = np.where(
            subset["Target_Volatility"] <= low_thresh,
            "Low Risk",
            np.where(subset["Target_Volatility"] <= high_thresh, "Medium Risk", "High Risk"),
        )
        subset["Target_Risk"] = subset["Target_Risk_Label"].map(risk_to_id)

    # One-hot encode Sector and align test columns with training columns
    train_enc = pd.get_dummies(train_df, columns=["Sector"], drop_first=True)
    test_enc = pd.get_dummies(test_df, columns=["Sector"], drop_first=True).reindex(
        columns=train_enc.columns, fill_value=0
    )
    sector_cols = [c for c in train_enc.columns if c.startswith("Sector_")]
    feature_cols = FEATURE_NUM_COLS + sector_cols

    # Scale numeric features using ONLY training statistics
    scaler = StandardScaler()
    X_train = train_enc[feature_cols].copy()
    X_test = test_enc[feature_cols].copy()
    X_train[FEATURE_NUM_COLS] = scaler.fit_transform(X_train[FEATURE_NUM_COLS])
    X_test[FEATURE_NUM_COLS] = scaler.transform(X_test[FEATURE_NUM_COLS])

    y_train_cls, y_test_cls = train_df["Target_Risk"].values, test_df["Target_Risk"].values
    y_train_reg, y_test_reg = train_df["Target_Volatility"].values, test_df["Target_Volatility"].values

    # Initialize XGBoost or Gradient Boosting fallback
    xgb_cls = (
        XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.05, random_state=42, eval_metric="mlogloss")
        if HAS_XGBOOST
        else GradientBoostingClassifier(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42)
    )
    xgb_reg = (
        XGBRegressor(n_estimators=150, max_depth=5, learning_rate=0.05, random_state=42)
        if HAS_XGBOOST
        else GradientBoostingRegressor(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42)
    )

    # Train 4 Classification Models
    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1),
        "XGBoost" if HAS_XGBOOST else "XGBoost (GB Fallback)": xgb_cls,
        "SVM (RBF)": SVC(kernel="rbf", C=1.0, probability=True, random_state=42),
    }

    cls_metrics, cls_preds = [], {}
    for name, model in classifiers.items():
        model.fit(X_train, y_train_cls)
        preds = model.predict(X_test)
        cls_preds[name] = preds
        cls_metrics.append(
            {
                "Model": name,
                "Accuracy (%)": accuracy_score(y_test_cls, preds) * 100,
                "Macro Precision (%)": precision_score(y_test_cls, preds, average="macro", zero_division=0) * 100,
                "Macro Recall (%)": recall_score(y_test_cls, preds, average="macro", zero_division=0) * 100,
                "Macro F1 (%)": f1_score(y_test_cls, preds, average="macro", zero_division=0) * 100,
            }
        )

    cls_results_df = pd.DataFrame(cls_metrics).sort_values("Macro F1 (%)", ascending=False).reset_index(drop=True)

    # Train 2 Regression Models
    regressors = {
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200, max_depth=12, random_state=42, n_jobs=-1
        ),
        "XGBoost Regressor" if HAS_XGBOOST else "XGBoost Regressor (GB Fallback)": xgb_reg,
    }

    reg_metrics = []
    reg_preds = {PERSISTENCE: test_df["Rolling_Volatility_10"].to_numpy()}
    for name, model in regressors.items():
        model.fit(X_train, y_train_reg)
        reg_preds[name] = model.predict(X_test)

    for name, preds in reg_preds.items():
        reg_metrics.append(
            {
                "Model": name,
                "MAE": mean_absolute_error(y_test_reg, preds),
                "RMSE": float(np.sqrt(mean_squared_error(y_test_reg, preds))),
            }
        )

    reg_results_df = pd.DataFrame(reg_metrics).sort_values("RMSE").reset_index(drop=True)

    return {
        "train_df": train_df,
        "test_df": test_df,
        "split_date": split_date,
        "low_thresh": low_thresh,
        "high_thresh": high_thresh,
        "feature_cols": feature_cols,
        "scaler": scaler,
        "classifiers": classifiers,
        "cls_results_df": cls_results_df,
        "cls_preds": cls_preds,
        "y_test_cls": y_test_cls,
        "regressors": regressors,
        "reg_results_df": reg_results_df,
        "reg_preds": reg_preds,
        "y_test_reg": y_test_reg,
    }


def build_feature_row(raw_row: pd.Series, feature_cols: list, scaler: StandardScaler) -> pd.DataFrame:
    """Convert one stock observation into a scaled DataFrame row for prediction."""
    row_dict = {col: 0.0 for col in feature_cols}
    for col in FEATURE_NUM_COLS:
        row_dict[col] = float(raw_row[col])
    sector_col = f"Sector_{raw_row['Sector']}"
    if sector_col in row_dict:
        row_dict[sector_col] = 1.0
    row_df = pd.DataFrame([row_dict], columns=feature_cols)
    row_df[FEATURE_NUM_COLS] = scaler.transform(row_df[FEATURE_NUM_COLS])
    return row_df
