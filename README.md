# Sales & Demand Forecasting – Superstore Dataset

This project implements a simple but business-ready **sales forecasting system** using the classic **Sample Superstore** dataset.  
It was built as part of the **Future Interns – Machine Learning Task 1 (2026)** on sales & demand forecasting.

## Project Goal

- Clean and prepare historical sales data  
- Engineer time-based features (trend and seasonality)  
- Train and evaluate a forecasting model  
- Generate clear visualizations of past and future sales  
- Explain the results in **business language** for non-technical stakeholders  

## Dataset

- File used: `Sample - Superstore.csv`  
- Expected location: project root (same folder as the code)
- Key columns used: `Order Date`, `Sales`

Data is aggregated to **daily total sales** and then used for forecasting.

## How to Run

1. Install Python 3.12+ and create/activate a virtual environment (recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Place `Sample - Superstore.csv` in the project root (same folder as `sales_forecasting_superstore.py`).

4. Run the main script:

```bash
python sales_forecasting_superstore.py
```

This will:
- Load and clean the data  
- Train a **RandomForestRegressor** forecasting model  
- Evaluate performance on a time-based test split  
- Generate several visualizations as `.png` files  
- Save a text report with metrics and business interpretation  

## Outputs

After running the script, you will get:

- `historical_vs_prediction.png`  
  - Historical daily sales with model predictions over the test period.
- `future_forecast.png`  
  - Forecasted daily sales for the next 90 days, with recent history for context.
- `daily_sales_with_ma7.png`  
  - Daily sales plus a 7‑day moving average line (trend).
- `monthly_total_sales.png`  
  - Bar chart of total sales per month.
- `daily_sales_distribution.png`  
  - Histogram of daily sales values.
- `forecast_report.txt`  
  - Text summary including MAE, RMSE, MAPE and a **business-friendly explanation** of how the forecast can support inventory, cash-flow, staffing, and marketing decisions.

These artifacts are ready to be uploaded as part of an internship submission or shared on LinkedIn / GitHub.

## Files in This Repository

- `sales_forecasting_superstore.py` – main Python script that runs the end‑to‑end workflow.  
- `requirements.txt` – pinned Python dependencies.  
- `README.md` – project overview and usage instructions.  
- (Generated at runtime) forecast plots and `forecast_report.txt`.

## Business Interpretation (Example)

On a recent run, the model produced approximate metrics like:

- **MAE** ≈ 2,028 currency units per day  
- **RMSE** ≈ 2,474 currency units per day  
- **MAPE** is very high because many days have very low sales; in this situation MAE and RMSE are more reliable indicators.

Despite being a simple model, the forecast can help a **store owner or business manager** to:

- Plan stock for upcoming high- and low-demand periods  
- Schedule expenses and investments based on expected cash inflows  
- Adjust staffing levels around expected busy/quiet periods  
- Plan marketing campaigns for weeks where demand is predicted to be lower  

## How to Upload to GitHub

From the project root (`c:\FUTURE_ML_01` on Windows):

```bash
git init
git add README.md requirements.txt sales_forecasting_superstore.py "Sample - Superstore.csv"
git commit -m "Add sales forecasting project for Future Interns 2026"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

Then share your repository link and screenshots of the plots/report as part of your **Future Interns** application.

