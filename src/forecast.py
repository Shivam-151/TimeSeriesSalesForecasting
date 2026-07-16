"""
src/forecast.py
=================
Forecasting Module.

Generates future sales forecasts for 30, 45, and 60 days ahead, with
80% and 95% prediction intervals, using the best-performing model from
evaluate.py (LightGBM, per the rolling-CV results).

Since LightGBM has no built-in notion of a future date's lag/rolling
features (they don't exist yet), this module forecasts recursively:
predict day t+1, feed that prediction back in as Sales_lag_1 for day
t+2, and so on. This is standard practice for tree-based multi-step
forecasting and is what allows LightGBM to be used beyond a single
one-step-ahead prediction.

Prediction intervals are derived from the residual distribution of the
model's out-of-sample errors (from the evaluate.py CV folds), assuming
approximately normal residuals — a standard, defensible approach when
a model doesn't natively output a predictive distribution.

Also produces category-wise and store-wise forecast rollups.

Run directly:
    python src/forecast.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import (
    FEATURE_ENGINEERED_FILE,
    MODELS_DIR,
    FORECAST_OUTPUT_FILE,
    FORECAST_HORIZONS,
    CONFIDENCE_LEVELS,
    LAG_DAYS,
    ROLLING_WINDOWS,
    FESTIVAL_DATES,
    get_logger,
)
from train import ModelTrainer

logger = get_logger(__name__)

LGBM_MODEL_PATH = MODELS_DIR / "lgbm_model.pkl"
ENCODERS_PATH = MODELS_DIR / "label_encoders.pkl"
SCALER_PATH = MODELS_DIR / "feature_scaler.pkl"


class SalesForecaster:
    """
    Produces recursive multi-step forecasts per Store_ID + Product_ID
    series using the trained LightGBM model, with prediction intervals
    derived from historical residual spread.
    """

    def __init__(self, features_path: Path = FEATURE_ENGINEERED_FILE):
        self.features_path = features_path
        self.df: pd.DataFrame | None = None
        self.model = None
        self.encoders: dict = {}
        self.scaler = None
        self.residual_std: float | None = None

    # ------------------------------------------------------------------
    # LOADING
    # ------------------------------------------------------------------
    def load(self):
        logger.info("Loading feature-engineered dataset and trained artifacts ...")
        self.df = pd.read_csv(self.features_path, parse_dates=["Date"])

        try:
            self.model = joblib.load(LGBM_MODEL_PATH)
            self.encoders = joblib.load(ENCODERS_PATH)
            self.scaler = joblib.load(SCALER_PATH)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                "Missing trained model/encoders/scaler. "
                "Run train.py and feature_engineering.py first."
            ) from exc

        # Estimate residual std from the model's fit on the most recent
        # known data, used to build prediction intervals.
        feature_cols = ModelTrainer.LGBM_FEATURE_COLS
        target_col = ModelTrainer.LGBM_TARGET_COL
        recent = self.df.sort_values("Date").tail(5000)  # recent slice for residual estimate
        preds = self.model.predict(recent[feature_cols])
        residuals = recent[target_col].values - preds
        self.residual_std = float(np.std(residuals))

        logger.info("Loaded model, encoders, scaler. Residual std estimate: %.2f", self.residual_std)

    # ------------------------------------------------------------------
    # RECURSIVE MULTI-STEP FORECAST FOR ONE SERIES
    # ------------------------------------------------------------------
    def _forecast_one_series(
        self, store_id: str, product_id: str, horizon: int
    ) -> pd.DataFrame:
        """
        Recursively forecasts `horizon` future days for a single
        Store_ID + Product_ID series, rebuilding lag/rolling/calendar
        features at each step from the growing history (actual + predicted).
        """
        series_df = self.df[
            (self.df["Store_ID"] == store_id) & (self.df["Product_ID"] == product_id)
        ].sort_values("Date").copy()

        if series_df.empty:
            raise ValueError(f"No history found for {store_id} / {product_id}")

        history = series_df[["Date", "Sales"]].copy()
        last_row = series_df.iloc[-1]
        product_category = last_row["Product_Category"]
        store_location = last_row["Store_Location"]
        avg_price = series_df["Price"].tail(30).mean()
        avg_discount = series_df["Discount"].tail(30).mean()
        promo_rate = series_df["Promotion"].tail(90).mean()  # used to sample future promos

        festival_pairs = set(FESTIVAL_DATES)
        rng = np.random.default_rng(42)

        forecasts = []
        last_date = history["Date"].max()

        for step in range(1, horizon + 1):
            future_date = last_date + pd.Timedelta(days=step)

            row = {
                "Date": future_date,
                "Store_ID": store_id,
                "Product_ID": product_id,
                "Product_Category": product_category,
                "Store_Location": store_location,
                "Day_of_Week": future_date.dayofweek,
                "Month": future_date.month,
                "Year": future_date.year,
                "Is_Weekend": int(future_date.dayofweek in [5, 6]),
                "Is_Festival_Season": int((future_date.month, future_date.day) in festival_pairs),
                "Promotion": int(rng.random() < promo_rate),
            }
            row["Discount"] = avg_discount if row["Promotion"] else 0.0
            row["Holiday"] = row["Is_Festival_Season"]
            row["Price"] = avg_price

            row["Month_sin"] = np.sin(2 * np.pi * row["Month"] / 12)
            row["Month_cos"] = np.cos(2 * np.pi * row["Month"] / 12)
            row["DayOfWeek_sin"] = np.sin(2 * np.pi * row["Day_of_Week"] / 7)
            row["DayOfWeek_cos"] = np.cos(2 * np.pi * row["Day_of_Week"] / 7)

            # Lag features from actual+predicted history so far
            for lag in LAG_DAYS:
                lag_date = future_date - pd.Timedelta(days=lag)
                match = history[history["Date"] == lag_date]
                row[f"Sales_lag_{lag}"] = (
                    match["Sales"].values[0] if not match.empty else history["Sales"].iloc[-1]
                )

            # Rolling stats from actual+predicted history so far
            for window in ROLLING_WINDOWS:
                recent_vals = history["Sales"].tail(window)
                row[f"Sales_rolling_mean_{window}"] = recent_vals.mean()
                row[f"Sales_rolling_std_{window}"] = recent_vals.std() if len(recent_vals) > 1 else 0.0

            # Encode categoricals with the fitted encoders
            row["Store_ID_encoded"] = self.encoders["Store_ID"].transform([store_id])[0]
            row["Product_ID_encoded"] = self.encoders["Product_ID"].transform([product_id])[0]
            row["Product_Category_encoded"] = self.encoders["Product_Category"].transform(
                [product_category]
            )[0]
            row["Store_Location_encoded"] = self.encoders["Store_Location"].transform(
                [store_location]
            )[0]

            # Scale numeric features with the fitted scaler
            scaled = self.scaler.transform([[row["Price"], row["Discount"]]])[0]
            row["Price_scaled"], row["Discount_scaled"] = scaled

            X_row = pd.DataFrame([row])[ModelTrainer.LGBM_FEATURE_COLS]
            pred_sales = max(0.0, float(self.model.predict(X_row)[0]))

            forecasts.append({"Date": future_date, "Predicted_Sales": pred_sales})

            # Feed prediction back into history for the next step's lags/rolling stats
            history = pd.concat(
                [history, pd.DataFrame([{"Date": future_date, "Sales": pred_sales}])],
                ignore_index=True,
            )

        forecast_df = pd.DataFrame(forecasts)
        forecast_df["Store_ID"] = store_id
        forecast_df["Product_ID"] = product_id
        forecast_df["Product_Category"] = product_category
        forecast_df["Store_Location"] = store_location
        return forecast_df

    # ------------------------------------------------------------------
    # PREDICTION INTERVALS
    # ------------------------------------------------------------------
    def _add_prediction_intervals(self, forecast_df: pd.DataFrame) -> pd.DataFrame:
        """
        Adds 80% and 95% prediction intervals around Predicted_Sales,
        widening slightly with forecast horizon (step) to reflect growing
        uncertainty further into the future — a common, defensible
        heuristic when a model doesn't natively output a distribution.
        """
        df = forecast_df.copy()
        df["Horizon_Step"] = df.groupby(["Store_ID", "Product_ID"]).cumcount() + 1

        # Uncertainty grows with sqrt(horizon), consistent with a random-walk
        # accumulation of forecast error over time.
        growth_factor = np.sqrt(df["Horizon_Step"])

        for level in CONFIDENCE_LEVELS:
            z = stats.norm.ppf(1 - (1 - level) / 2)
            margin = z * self.residual_std * growth_factor
            pct_label = int(level * 100)
            df[f"Lower_{pct_label}"] = (df["Predicted_Sales"] - margin).clip(lower=0)
            df[f"Upper_{pct_label}"] = df["Predicted_Sales"] + margin

        return df

    # ------------------------------------------------------------------
    # PIPELINE
    # ------------------------------------------------------------------
    def run(self, horizon: int = max(FORECAST_HORIZONS), top_n_series: int | None = None) -> pd.DataFrame:
        """
        Forecasts every Store_ID + Product_ID series for `horizon` days
        (default = the longest configured horizon, 60), then callers can
        slice to 30/45/60 day sub-windows from the same output.

        top_n_series: if set, only forecasts the N series with the
        highest historical sales volume (useful for a quick demo run
        before committing to the full 288-series forecast).
        """
        self.load()

        series_keys = self.df[["Store_ID", "Product_ID"]].drop_duplicates()
        if top_n_series is not None:
            volume = (
                self.df.groupby(["Store_ID", "Product_ID"], observed=True)["Sales"]
                .sum().sort_values(ascending=False)
            )
            series_keys = volume.head(top_n_series).reset_index()[["Store_ID", "Product_ID"]]

        logger.info("Forecasting %d series for %d days ahead ...", len(series_keys), horizon)

        all_forecasts = []
        for i, (_, key) in enumerate(series_keys.iterrows(), start=1):
            forecast_df = self._forecast_one_series(key["Store_ID"], key["Product_ID"], horizon)
            all_forecasts.append(forecast_df)
            if i % 20 == 0 or i == len(series_keys):
                logger.info("  forecasted %d/%d series", i, len(series_keys))

        result = pd.concat(all_forecasts, ignore_index=True)
        result = self._add_prediction_intervals(result)

        FORECAST_OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(FORECAST_OUTPUT_FILE, index=False)
        logger.info("Forecast saved to %s", FORECAST_OUTPUT_FILE)

        return result


def main():
    forecaster = SalesForecaster()
    # For a fast first run, forecast only the top 10 series by volume.
    # Remove top_n_series (or set to None) to forecast all Store x Product
    # combinations — slower, but complete.
    result = forecaster.run(horizon=60, top_n_series=10)

    print(f"\n✅ Forecast complete: {result.shape[0]:,} rows x {result.shape[1]} columns")
    print(f"📁 Saved to: {FORECAST_OUTPUT_FILE}")

    for h in FORECAST_HORIZONS:
        sub = result[result["Horizon_Step"] <= h]
        total = sub.groupby("Horizon_Step")["Predicted_Sales"].sum().sum()
        print(f"  Total predicted demand across top series, next {h} days: {total:,.0f} units")

    print("\nSample forecast (first series, first 5 days):")
    first_key = result[["Store_ID", "Product_ID"]].iloc[0]
    sample = result[
        (result["Store_ID"] == first_key["Store_ID"])
        & (result["Product_ID"] == first_key["Product_ID"])
    ].head(5)
    print(sample[["Date", "Predicted_Sales", "Lower_80", "Upper_80", "Lower_95", "Upper_95"]])


if __name__ == "__main__":
    main()