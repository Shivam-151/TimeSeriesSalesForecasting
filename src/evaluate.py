"""
src/evaluate.py
=================
Model Evaluation Module.

Evaluates ARIMA, SARIMA, Holt-Winters, Prophet, and LightGBM using
ROLLING WINDOW CROSS-VALIDATION rather than a single train/test split,
so the reported metrics reflect how each model performs across several
different points in time (a single split can be lucky/unlucky).

For each of CV_N_SPLITS folds:
    - Expand the training window forward in time
    - Forecast the next TEST_SIZE_DAYS days
    - Score MAE, RMSE, MAPE, R2 against the actual values

Statistical models (ARIMA/SARIMA/Holt-Winters/Prophet) are evaluated on
the aggregate daily series. LightGBM is evaluated on the same aggregate
series by summing its per-row panel predictions back up to daily totals,
so all five models are compared on a like-for-like basis.

Run directly:
    python src/evaluate.py
"""

import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from prophet import Prophet
from lightgbm import LGBMRegressor

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import (
    FEATURE_ENGINEERED_FILE,
    MODEL_COMPARISON_FILE,
    TEST_SIZE_DAYS,
    CV_N_SPLITS,
    LGBM_PARAMS_DEFAULT,
    get_logger,
)
from train import ModelTrainer

logger = get_logger(__name__)
warnings.filterwarnings("ignore")


def mean_absolute_percentage_error(y_true, y_pred) -> float:
    """MAPE as a percentage, ignoring zero-actual days to avoid division by zero."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


class RollingWindowEvaluator:
    """
    Runs rolling-window cross-validation for all 5 models and produces
    a comparison table with MAE, RMSE, MAPE, and R2 averaged across folds.
    """

    def __init__(
        self,
        features_path: Path = FEATURE_ENGINEERED_FILE,
        n_splits: int = CV_N_SPLITS,
        horizon: int = TEST_SIZE_DAYS,
    ):
        self.features_path = features_path
        self.n_splits = n_splits
        self.horizon = horizon

        self.df: pd.DataFrame | None = None
        self.daily_series: pd.Series | None = None
        self.fold_boundaries: list[tuple[int, int]] = []
        self.results: list[dict] = []

    # ------------------------------------------------------------------
    # LOADING & FOLD SETUP
    # ------------------------------------------------------------------
    def load(self):
        logger.info("Loading feature-engineered dataset from %s", self.features_path)
        df = pd.read_csv(self.features_path, parse_dates=["Date"])
        self.df = df

        daily = df.groupby("Date", observed=True)["Sales"].sum().sort_index()
        daily.index = pd.DatetimeIndex(daily.index).to_period("D").to_timestamp()
        daily = daily.asfreq("D").interpolate()
        self.daily_series = daily

        # Build expanding-window folds: each fold's test window is `horizon`
        # days, folds step backward from the end of the series so the last
        # fold's test window ends at the very last available date.
        total_len = len(daily)
        min_train_size = total_len - self.n_splits * self.horizon
        if min_train_size < self.horizon * 2:
            raise ValueError(
                "Not enough data for the requested n_splits/horizon combination. "
                "Reduce CV_N_SPLITS or TEST_SIZE_DAYS in config.py."
            )

        for fold in range(self.n_splits):
            train_end = min_train_size + fold * self.horizon
            test_end = train_end + self.horizon
            self.fold_boundaries.append((train_end, test_end))

        logger.info(
            "Prepared %d rolling-window folds (train grows, test window = %d days each)",
            self.n_splits, self.horizon,
        )

    # ------------------------------------------------------------------
    # PER-MODEL FORECAST FOR A SINGLE FOLD
    # ------------------------------------------------------------------
    def _forecast_arima(self, train: pd.Series, steps: int) -> np.ndarray:
        model = ARIMA(train, order=(2, 1, 2)).fit()
        return model.forecast(steps=steps).values

    def _forecast_sarima(self, train: pd.Series, steps: int) -> np.ndarray:
        model = SARIMAX(
            train, order=(1, 1, 1), seasonal_order=(1, 1, 1, 7),
            enforce_stationarity=False, enforce_invertibility=False,
        ).fit(disp=False)
        return model.forecast(steps=steps).values

    def _forecast_holtwinters(self, train: pd.Series, steps: int) -> np.ndarray:
        model = ExponentialSmoothing(
            train, trend="add", seasonal="add", seasonal_periods=7,
        ).fit()
        return model.forecast(steps=steps).values

    def _forecast_prophet(self, train: pd.Series, steps: int) -> np.ndarray:
        prophet_df = train.reset_index()
        prophet_df.columns = ["ds", "y"]
        model = Prophet(
            yearly_seasonality=True, weekly_seasonality=True,
            daily_seasonality=False, seasonality_mode="multiplicative",
        )
        model.fit(prophet_df)
        future = model.make_future_dataframe(periods=steps, include_history=False)
        forecast = model.predict(future)
        return forecast["yhat"].values

    def _forecast_lgbm(self, train_end_date, test_dates) -> np.ndarray:
        """
        Trains LightGBM on the full panel up to train_end_date, predicts
        row-level Sales for the test window, then aggregates back to a
        daily total so it's comparable with the statistical models.
        """
        feature_cols = ModelTrainer.LGBM_FEATURE_COLS
        target_col = ModelTrainer.LGBM_TARGET_COL

        train_df = self.df[self.df["Date"] <= train_end_date]
        test_df = self.df[self.df["Date"].isin(test_dates)]

        model = LGBMRegressor(**LGBM_PARAMS_DEFAULT)
        model.fit(train_df[feature_cols], train_df[target_col])

        preds = model.predict(test_df[feature_cols])
        pred_df = test_df[["Date"]].copy()
        pred_df["pred"] = preds
        daily_pred = pred_df.groupby("Date", observed=True)["pred"].sum().reindex(test_dates)
        return daily_pred.values

    # ------------------------------------------------------------------
    # CROSS-VALIDATION LOOP
    # ------------------------------------------------------------------
    def run(self) -> pd.DataFrame:
        self.load()

        model_forecast_fns = {
            "ARIMA": self._forecast_arima,
            "SARIMA": self._forecast_sarima,
            "Holt-Winters": self._forecast_holtwinters,
            "Prophet": self._forecast_prophet,
        }

        for fold_idx, (train_end, test_end) in enumerate(self.fold_boundaries, start=1):
            train_series = self.daily_series.iloc[:train_end]
            test_series = self.daily_series.iloc[train_end:test_end]
            steps = len(test_series)

            logger.info(
                "Fold %d/%d | train=%s..%s | test=%s..%s",
                fold_idx, self.n_splits,
                train_series.index.min().date(), train_series.index.max().date(),
                test_series.index.min().date(), test_series.index.max().date(),
            )

            for model_name, forecast_fn in model_forecast_fns.items():
                try:
                    preds = forecast_fn(train_series, steps)
                    self._score_fold(model_name, fold_idx, test_series.values, preds)
                except Exception as exc:
                    logger.warning("Model %s failed on fold %d: %s", model_name, fold_idx, exc)

            try:
                lgbm_preds = self._forecast_lgbm(train_series.index.max(), test_series.index)
                self._score_fold("LightGBM", fold_idx, test_series.values, lgbm_preds)
            except Exception as exc:
                logger.warning("LightGBM failed on fold %d: %s", fold_idx, exc)

        return self._summarize()

    def _score_fold(self, model_name: str, fold_idx: int, y_true, y_pred):
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mape = mean_absolute_percentage_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)

        self.results.append({
            "Model": model_name, "Fold": fold_idx,
            "MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2,
        })
        logger.info(
            "  %-12s | MAE=%.2f RMSE=%.2f MAPE=%.2f%% R2=%.3f",
            model_name, mae, rmse, mape, r2,
        )

    def _summarize(self) -> pd.DataFrame:
        """Averages metrics across folds per model and ranks by MAPE (lower=better)."""
        results_df = pd.DataFrame(self.results)
        summary = (
            results_df.groupby("Model")[["MAE", "RMSE", "MAPE", "R2"]]
            .mean()
            .round(3)
            .sort_values("MAPE")
        )
        summary["Rank"] = range(1, len(summary) + 1)

        MODEL_COMPARISON_FILE.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(MODEL_COMPARISON_FILE)
        logger.info("Model comparison saved to %s", MODEL_COMPARISON_FILE)

        return summary


def main():
    evaluator = RollingWindowEvaluator()
    summary = evaluator.run()

    best_model = summary.index[0]

    print("\n" + "=" * 60)
    print("ROLLING WINDOW CROSS-VALIDATION RESULTS (averaged across folds)")
    print("=" * 60)
    print(summary.to_string())
    print("\n🏆 Best model (lowest MAPE):", best_model)
    print(f"📁 Full comparison saved to: {MODEL_COMPARISON_FILE}")


if __name__ == "__main__":
    main()