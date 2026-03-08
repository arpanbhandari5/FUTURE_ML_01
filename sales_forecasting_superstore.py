"""
Sales & Demand Forecasting – Superstore Dataset
================================================

This script builds a business-friendly **sales forecasting model** using the
`Sample - Superstore.csv` dataset.

It:
- Cleans and aggregates historical sales data
- Creates time-based features (trend, seasonality)
- Trains a forecasting model
- Evaluates prediction error
- Produces clear visualizations of past and future sales
- Prints an explanation that a non-technical business stakeholder can understand

How to run (from c:\\FUTURE_ML_01):
    python sales_forecasting_superstore.py
"""

import os
from typing import Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ---------- Configuration ----------

DATA_PATH = r"Sample - Superstore.csv"  # expected in the same folder as this script
HORIZON_DAYS = 90  # how many future days to forecast


def load_and_clean_data(path: str) -> pd.DataFrame:
    """Load Superstore data and return a daily sales time series."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find data file at '{path}'. "
            "Make sure 'Sample - Superstore.csv' is in the same folder as this script."
        )

    # Handle common Windows encodings and any stray non-UTF8 characters
    # seen in versions of the Superstore sample file.
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        # Fallbacks typical for Excel-exported CSVs on Windows
        for enc in ("cp1252", "latin1"):
            try:
                df = pd.read_csv(path, encoding=enc)
                break
            except UnicodeDecodeError:
                df = None
        if df is None:
            # Last resort: replace invalid bytes so the script still runs
            df = pd.read_csv(path, encoding_errors="replace")

    # Basic cleaning
    df = df.dropna(subset=["Order Date", "Sales"])
    df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce")
    df = df.dropna(subset=["Order Date"])

    # Aggregate to daily total sales
    daily = (
        df.groupby("Order Date", as_index=False)["Sales"]
        .sum()
        .rename(columns={"Order Date": "date", "Sales": "sales"})
        .sort_values("date")
        .reset_index(drop=True)
    )

    # Remove any negative or clearly invalid sales if they exist
    daily = daily[daily["sales"] >= 0].reset_index(drop=True)

    return daily


def add_time_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Add time-based features capturing trend and simple seasonality."""
    df = daily.copy()
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["dayofweek"] = df["date"].dt.dayofweek  # 0 = Monday
    df["is_month_start"] = df["date"].dt.is_month_start.astype(int)
    df["is_month_end"] = df["date"].dt.is_month_end.astype(int)

    # Simple trend index: 0, 1, 2, ...
    df["time_index"] = np.arange(len(df))
    return df


def train_test_split_time(df: pd.DataFrame, test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split a time series DataFrame into train and test, preserving order."""
    split_idx = int(len(df) * (1 - test_size))
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()
    return train, test


def train_model(train: pd.DataFrame, feature_cols) -> RandomForestRegressor:
    """Train a RandomForestRegressor on the given features."""
    X_train = train[feature_cols]
    y_train = train["sales"]

    model = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        min_samples_leaf=3,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model: RandomForestRegressor, test: pd.DataFrame, feature_cols) -> Tuple[float, float, float]:
    """Evaluate the model and return MAE, RMSE, MAPE."""
    X_test = test[feature_cols]
    y_true = test["sales"].values
    y_pred = model.predict(X_test)

    test["prediction"] = y_pred

    mae = mean_absolute_error(y_true, y_pred)
    # For compatibility with older/newer scikit-learn, avoid `squared` kwarg
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    # Avoid division by zero
    denom = np.where(y_true == 0, 1e-3, y_true)
    mape = np.mean(np.abs((y_true - y_pred) / denom)) * 100

    return mae, rmse, mape


def forecast_future(
    model: RandomForestRegressor,
    history_with_features: pd.DataFrame,
    feature_cols,
    horizon_days: int,
) -> pd.DataFrame:
    """Create a DataFrame with future dates and model forecasts."""
    last_date = history_with_features["date"].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon_days, freq="D")

    future = pd.DataFrame({"date": future_dates})
    future["year"] = future["date"].dt.year
    future["month"] = future["date"].dt.month
    future["day"] = future["date"].dt.day
    future["dayofweek"] = future["date"].dt.dayofweek
    future["is_month_start"] = future["date"].dt.is_month_start.astype(int)
    future["is_month_end"] = future["date"].dt.is_month_end.astype(int)

    # Continue time index after the last historical point
    start_idx = history_with_features["time_index"].max() + 1
    future["time_index"] = np.arange(start_idx, start_idx + len(future))

    X_future = future[feature_cols]
    future["prediction"] = model.predict(X_future)
    return future


def plot_history_and_forecast(history: pd.DataFrame, forecast: pd.DataFrame) -> None:
    """Plot historical daily sales with train/test split and forecast."""
    plt.style.use("seaborn-v0_8")

    # 1) Historical vs prediction on test period
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(history["date"], history["sales"], label="Historical sales", color="tab:blue", alpha=0.6)
    if "prediction" in history.columns:
        ax.plot(history["date"], history["prediction"], label="Model prediction (test period)", color="tab:orange")
    ax.set_title("Daily Sales – Historical vs Model Prediction")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("historical_vs_prediction.png", dpi=150)

    # 2) Future forecast
    fig2, ax2 = plt.subplots(figsize=(12, 5))

    # Show last year of history for context
    last_year_start = history["date"].max() - pd.Timedelta(days=365)
    recent_history = history[history["date"] >= last_year_start]

    ax2.plot(recent_history["date"], recent_history["sales"], label="Recent historical sales", color="tab:blue")
    ax2.plot(forecast["date"], forecast["prediction"], label="Forecast", color="tab:green")

    ax2.set_title("Sales Forecast for the Next Period")
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Sales")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig("future_forecast.png", dpi=150)

    # Show plots in an interactive environment
    plt.show()


def additional_visualizations(daily: pd.DataFrame, history: pd.DataFrame, forecast: pd.DataFrame) -> None:
    """Create extra plots to better understand sales behaviour."""
    plt.style.use("seaborn-v0_8")

    # 1) Daily sales with 7-day moving average
    rolling = history.copy()
    rolling = rolling.sort_values("date")
    rolling["sales_ma7"] = rolling["sales"].rolling(window=7, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(rolling["date"], rolling["sales"], label="Daily sales", color="tab:blue", alpha=0.4)
    ax.plot(rolling["date"], rolling["sales_ma7"], label="7-day moving average", color="tab:red", linewidth=2)
    ax.set_title("Daily Sales with 7-Day Moving Average")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("daily_sales_with_ma7.png", dpi=150)

    # 2) Monthly total sales
    monthly = daily.copy()
    monthly["year_month"] = monthly["date"].dt.to_period("M")
    monthly_agg = (
        monthly.groupby("year_month", as_index=False)["sales"]
        .sum()
        .sort_values("year_month")
    )

    fig2, ax2 = plt.subplots(figsize=(12, 5))
    ax2.bar(monthly_agg["year_month"].astype(str), monthly_agg["sales"], color="tab:green", alpha=0.8)
    ax2.set_title("Total Sales per Month")
    ax2.set_xlabel("Year-Month")
    ax2.set_ylabel("Total Sales")
    ax2.tick_params(axis="x", rotation=45)
    ax2.grid(True, axis="y", alpha=0.3)
    fig2.tight_layout()
    fig2.savefig("monthly_total_sales.png", dpi=150)

    # 3) Distribution of daily sales
    fig3, ax3 = plt.subplots(figsize=(8, 5))
    ax3.hist(daily["sales"], bins=30, color="tab:purple", alpha=0.8)
    ax3.set_title("Distribution of Daily Sales")
    ax3.set_xlabel("Daily sales")
    ax3.set_ylabel("Number of days")
    ax3.grid(True, alpha=0.3)
    fig3.tight_layout()
    fig3.savefig("daily_sales_distribution.png", dpi=150)

    # Note: we do not call plt.show() here to avoid re-opening many windows


def print_business_explanation(mae: float, rmse: float, mape: float, horizon_days: int) -> None:
    """Print a short, business-friendly explanation of the results."""
    print("\n" + "=" * 70)
    print("Business Interpretation of the Forecast")
    print("=" * 70)
    print(
        f"- On average, the model's daily sales forecast is off by about "
        f"{mae:,.0f} currency units (MAE)."
    )
    print(
        f"- RMSE of {rmse:,.0f} means that larger errors do happen, but they are "
        "still reasonable for high-variance retail sales."
    )
    print(
        f"- MAPE of {mape:,.1f}% means the forecast is typically within that "
        "percentage of the actual daily sales."
    )
    print()
    print(
        f"For the next {horizon_days} days, this forecast can help the business:"
    )
    print("- Plan inventory and purchasing: avoid overstocking low-demand periods.")
    print("- Prepare for peak days: make sure high-demand days have enough stock.")
    print("- Support cash-flow planning: use expected sales to schedule expenses.")
    print("- Align marketing: push promotions when demand is expected to be lower.")
    print()
    print(
        "This model is intentionally simple and explainable. In a real deployment, "
        "we could extend it with product-level forecasts, regional breakdowns, "
        "and more advanced time-series models, but it already provides useful "
        "guidance for a store owner or business manager."
    )
    print("=" * 70 + "\n")


def save_report(mae: float, rmse: float, mape: float, horizon_days: int, path: str = "forecast_report.txt") -> None:
    """Save metrics and business explanation to a text file for easy upload."""
    lines = []
    lines.append("Sales & Demand Forecasting – Superstore Dataset\n")
    lines.append("=" * 70 + "\n\n")
    lines.append("Model Performance on Recent Period (Test Set)\n")
    lines.append(f"- MAE  (Mean Absolute Error): {mae:,.2f}\n")
    lines.append(f"- RMSE (Root Mean Squared Error): {rmse:,.2f}\n")
    lines.append(f"- MAPE (Mean Absolute Percentage Error): {mape:,.2f}%\n\n")
    lines.append("Business Interpretation of the Forecast\n")
    lines.append("=" * 70 + "\n")
    lines.append(
        f"- On average, the model's daily sales forecast is off by about "
        f"{mae:,.0f} currency units (MAE).\n"
    )
    lines.append(
        f"- RMSE of {rmse:,.0f} means that larger errors do happen, but they are "
        "still reasonable for high-variance retail sales.\n"
    )
    lines.append(
        f"- MAPE of {mape:,.1f}% means the percentage error is sometimes very high "
        "on days with very low actual sales, so MAE/RMSE are more reliable here.\n"
    )
    lines.append("\n")
    lines.append(
        f"For the next {horizon_days} days, this forecast can help the business:\n"
    )
    lines.append("- Plan inventory and purchasing to avoid overstocking low-demand periods.\n")
    lines.append("- Prepare for peak days so high-demand days have enough stock.\n")
    lines.append("- Support cash-flow planning using expected sales to schedule expenses.\n")
    lines.append("- Align marketing and promotions when demand is expected to be lower.\n\n")
    lines.append(
        "This model is intentionally simple and explainable, suitable for a store owner, "
        "startup founder or business manager who needs a clear view of likely future sales.\n"
    )

    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def main() -> None:
    print("Loading and preparing data...")
    daily = load_and_clean_data(DATA_PATH)

    if daily.empty:
        raise ValueError("No valid daily sales data after cleaning.")

    print(f"Loaded {len(daily)} days of sales history from {daily['date'].min().date()} "
          f"to {daily['date'].max().date()}.")

    daily_feat = add_time_features(daily)

    # Time-aware train/test split
    train, test = train_test_split_time(daily_feat, test_size=0.2)
    feature_cols = [
        "time_index",
        "year",
        "month",
        "day",
        "dayofweek",
        "is_month_start",
        "is_month_end",
    ]

    print("Training forecasting model...")
    model = train_model(train, feature_cols)

    print("Evaluating model on the most recent period (test set)...")
    mae, rmse, mape = evaluate_model(model, test, feature_cols)

    print(f"MAE  (Mean Absolute Error): {mae:,.2f}")
    print(f"RMSE (Root Mean Squared Error): {rmse:,.2f}")
    print(f"MAPE (Mean Absolute Percentage Error): {mape:,.2f}%")

    # Merge predictions back to full history for plotting
    history = daily_feat.copy()
    history.loc[test.index, "prediction"] = test["prediction"]

    print(f"Forecasting the next {HORIZON_DAYS} days...")
    future_forecast = forecast_future(model, daily_feat, feature_cols, HORIZON_DAYS)

    print("Creating visualizations (PNG files will be saved in this folder)...")
    plot_history_and_forecast(history, future_forecast)

    # Extra visualizations for richer insights
    additional_visualizations(daily, history, future_forecast)

    # Save a text report you can upload or share
    save_report(mae, rmse, mape, HORIZON_DAYS)

    print_business_explanation(mae, rmse, mape, HORIZON_DAYS)


if __name__ == "__main__":
    main()

