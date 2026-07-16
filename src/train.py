"""
src/train.py
=============
Model Training Module.

Trains and saves five forecasting models on the daily aggregated sales
series (and, for LightGBM, on the full feature-engineered panel):

    1. ARIMA
    2. SARIMA
    3. Holt-Winters Exponential Smoothing
    4. Facebook Prophet
    5. LightGBM Regressor

Statistical models (ARIMA/SARIMA/Holt-Winters/Prophet) are fit on the
company-wide daily total, since fitting a separate ARIMA per Store x
Product (288 series) is out of scope for a single evaluation pass and
is standard practice to first validate approach at the aggregate level.
LightGBM is trained on the full panel (all Store/Product rows) since
tree models handle many series at once via categorical features.

Run directly:
    python src/train.py
"""

import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from prophet import Prophet
from lightgbm import LGBMRegressor

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import (
    FEATURE_ENGINEERED_FILE,
    MODELS_DIR,
    TEST_SIZE_DAYS,
    LGBM_PARAMS_DEFAULT,
    get_logger,
)

logger = get_logger(__name__)
warnings.filterwarnings("ignore")  # statsmodels/prophet are noisy with convergence warnings

ARIMA_MODEL_PATH = MODELS_DIR / "arima_model.pkl"
SARIMA_MODEL_PATH = MODELS_DIR / "sarima_model.pkl"
HOLTWINTERS_MODEL_PATH = MODELS_DIR / "holtwinters_model.pkl"
PROPHET_MODEL_PATH = MODELS_DIR / "prophet_model.pkl"
LGBM_MODEL_PATH = MODELS_DIR / "lgbm_model.pkl"


class ModelTrainer:
    """
    Trains ARIMA, SARIMA, Holt-Winters, Prophet, and LightGBM on the
    prepared dataset, and persists each fitted model to disk.
    """

    LGBM_FEATURE_COLS = [
        "Store_ID_encoded", "Product_ID_encoded", "Product_Category_encoded",
        "Store_Location_encoded", "Price_scaled", "Discount_scaled",
        "Promotion", "Holiday", "Is_Weekend", "Is_Festival_Season",
        "Month_sin", "Month_cos", "DayOfWeek_sin", "DayOfWeek_cos",
        "Sales_lag_1", "Sales_lag_7", "Sales_lag_14", "Sales_lag_30",
        "Sales_rolling_mean_7", "Sales_rolling_std_7",
        "Sales_rolling_mean_14", "Sales_rolling_std_14",
        "Sales_rolling_mean_30", "Sales_rolling_std_30",
    ]
    LGBM_TARGET_COL = "Sales"

    def __init__(self, features_path: Path = FEATURE_ENGINEERED_FILE):
        self.features_path = features_path
        self.df: pd.DataFrame | None = None
        self.daily_series: pd.Series | None = None

        self.train_daily: pd.Series | None = None
        self.test_daily: pd.Series | None = None

        self.models: dict = {}

    # ------------------------------------------------------------------
    # LOADING
    # ------------------------------------------------------------------
    def load(self) -> pd.DataFrame:
        try:
            logger.info("Loading feature-engineered dataset from %s", self.features_path)
            df = pd.read_csv(self.features_path, parse_dates=["Date"])
        except FileNotFoundError as exc:
            logger.error("Feature file not found at %s", self.features_path)
            raise FileNotFoundError(
                f"Could not find {self.features_path}. Run src/feature_engineering.py first."
            ) from exc

        self.df = df

        self.daily_series = (
            df.groupby("Date", observed=True)["Sales"].sum().sort_index()
        )
        self.daily_series.index = pd.DatetimeIndex(self.daily_series.index).to_period("D").to_timestamp()
        self.daily_series = self.daily_series.asfreq("D")
        self.daily_series = self.daily_series.interpolate()  # fill any calendar gaps

        self.train_daily = self.daily_series.iloc[:-TEST_SIZE_DAYS]
        self.test_daily = self.daily_series.iloc[-TEST_SIZE_DAYS:]

        logger.info(
            "Daily series length: %d (train=%d, test=%d)",
            len(self.daily_series), len(self.train_daily), len(self.test_daily),
        )
        return df

    # ------------------------------------------------------------------
    # 1. ARIMA
    # ------------------------------------------------------------------
    def train_arima(self, order=(2, 1, 2)):
        logger.info("Training ARIMA%s ...", order)
        model = ARIMA(self.train_daily, order=order)
        fitted = model.fit()
        self.models["ARIMA"] = fitted
        joblib.dump(fitted, ARIMA_MODEL_PATH)
        logger.info("ARIMA trained. AIC=%.2f. Saved to %s", fitted.aic, ARIMA_MODEL_PATH)
        return fitted

    # ------------------------------------------------------------------
    # 2. SARIMA
    # ------------------------------------------------------------------
    def train_sarima(self, order=(1, 1, 1), seasonal_order=(1, 1, 1, 7)):
        """Seasonal order uses weekly seasonality (period=7) since weekday
        patterns (weekend uplift) are the dominant short-cycle signal."""
        logger.info("Training SARIMA%s x %s ...", order, seasonal_order)
        model = SARIMAX(
            self.train_daily, order=order, seasonal_order=seasonal_order,
            enforce_stationarity=False, enforce_invertibility=False,
        )
        fitted = model.fit(disp=False)
        self.models["SARIMA"] = fitted
        joblib.dump(fitted, SARIMA_MODEL_PATH)
        logger.info("SARIMA trained. AIC=%.2f. Saved to %s", fitted.aic, SARIMA_MODEL_PATH)
        return fitted

    # ------------------------------------------------------------------
    # 3. HOLT-WINTERS
    # ------------------------------------------------------------------
    def train_holtwinters(self, seasonal_periods=7):
        logger.info("Training Holt-Winters Exponential Smoothing ...")
        model = ExponentialSmoothing(
            self.train_daily, trend="add", seasonal="add",
            seasonal_periods=seasonal_periods,
        )
        fitted = model.fit()
        self.models["Holt-Winters"] = fitted
        joblib.dump(fitted, HOLTWINTERS_MODEL_PATH)
        logger.info("Holt-Winters trained. Saved to %s", HOLTWINTERS_MODEL_PATH)
        return fitted

    # ------------------------------------------------------------------
    # 4. PROPHET
    # ------------------------------------------------------------------
    def train_prophet(self):
        logger.info("Training Facebook Prophet ...")
        prophet_df = self.train_daily.reset_index()
        prophet_df.columns = ["ds", "y"]

        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            seasonality_mode="multiplicative",
        )
        model.fit(prophet_df)
        self.models["Prophet"] = model
        joblib.dump(model, PROPHET_MODEL_PATH)
        logger.info("Prophet trained. Saved to %s", PROPHET_MODEL_PATH)
        return model

    # ------------------------------------------------------------------
    # 5. LIGHTGBM
    # ------------------------------------------------------------------
    def train_lgbm(self):
        logger.info("Training LightGBM Regressor on full panel ...")
        df = self.df.copy()

        cutoff_date = self.daily_series.index[-TEST_SIZE_DAYS]
        train_df = df[df["Date"] < cutoff_date]
        test_df = df[df["Date"] >= cutoff_date]

        X_train = train_df[self.LGBM_FEATURE_COLS]
        y_train = train_df[self.LGBM_TARGET_COL]
        X_test = test_df[self.LGBM_FEATURE_COLS]
        y_test = test_df[self.LGBM_TARGET_COL]

        model = LGBMRegressor(**LGBM_PARAMS_DEFAULT)
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            eval_metric="mae",
            callbacks=[],
        )
        self.models["LightGBM"] = model
        joblib.dump(model, LGBM_MODEL_PATH)
        logger.info("LightGBM trained on %d rows. Saved to %s", len(X_train), LGBM_MODEL_PATH)
        return model

    # ------------------------------------------------------------------
    # PIPELINE
    # ------------------------------------------------------------------
    def run(self) -> dict:
        """Trains all five models and returns the fitted-models dict."""
        self.load()

        MODELS_DIR.mkdir(parents=True, exist_ok=True)

        self.train_arima()
        self.train_sarima()
        self.train_holtwinters()
        self.train_prophet()
        self.train_lgbm()

        logger.info("All 5 models trained: %s", list(self.models.keys()))
        return self.models


def main():
    trainer = ModelTrainer()
    models = trainer.run()

    print(f"\n✅ Training complete. Models trained: {list(models.keys())}")
    print(f"📁 Saved to: {MODELS_DIR}")
    print(f"\nTrain period: {trainer.train_daily.index.min().date()} → {trainer.train_daily.index.max().date()}")
    print(f"Test period:  {trainer.test_daily.index.min().date()} → {trainer.test_daily.index.max().date()}")


if __name__ == "__main__":
    main()