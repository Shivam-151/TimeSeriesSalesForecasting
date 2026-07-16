"""
src/feature_engineering.py
=============================
Feature Engineering Module.

Takes the cleaned dataset (data/processed/sales_data_processed.csv) and
builds the full feature set needed by the forecasting models:

    - Calendar features (day of week, month, year, weekend flag, festival flag)
    - Lag features (Sales_lag_1, _7, _14, _30)
    - Rolling mean / rolling std features (7, 14, 30-day windows)
    - Holiday & promotion features (already present, kept + interacted)
    - Categorical encoding (Store_ID, Product_ID, Product_Category,
      Store_Location) via label encoding, saved for reuse at inference time
    - Numeric scaling (Price, Discount) via StandardScaler, saved for reuse

Lag/rolling features are computed per Store_ID + Product_ID group, since
mixing series across different stores/products would leak information
across unrelated time series.

Run directly:
    python src/feature_engineering.py
"""

import sys
import joblib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import (
    PROCESSED_SALES_FILE,
    FEATURE_ENGINEERED_FILE,
    MODELS_DIR,
    LAG_DAYS,
    ROLLING_WINDOWS,
    FESTIVAL_DATES,
    get_logger,
)

logger = get_logger(__name__)

ENCODERS_PATH = MODELS_DIR / "label_encoders.pkl"
SCALER_PATH = MODELS_DIR / "feature_scaler.pkl"


class FeatureEngineer:
    """
    Builds the full model-ready feature set from the cleaned sales dataset.
    """

    CATEGORICAL_COLS = ["Store_ID", "Product_ID", "Product_Category", "Store_Location"]
    SCALE_COLS = ["Price", "Discount"]

    def __init__(self, processed_path: Path = PROCESSED_SALES_FILE):
        self.processed_path = processed_path
        self.df: pd.DataFrame | None = None
        self.encoders: dict[str, LabelEncoder] = {}
        self.scaler: StandardScaler | None = None

    # ------------------------------------------------------------------
    # LOADING
    # ------------------------------------------------------------------
    def load(self) -> pd.DataFrame:
        try:
            logger.info("Loading processed dataset from %s", self.processed_path)
            df = pd.read_csv(self.processed_path, parse_dates=["Date"])
        except FileNotFoundError as exc:
            logger.error("Processed dataset not found at %s", self.processed_path)
            raise FileNotFoundError(
                f"Could not find {self.processed_path}. Run src/preprocessing.py first."
            ) from exc

        df = df.sort_values(["Store_ID", "Product_ID", "Date"]).reset_index(drop=True)
        self.df = df
        logger.info("Loaded dataset shape: %s", df.shape)
        return df

    # ------------------------------------------------------------------
    # CALENDAR FEATURES
    # ------------------------------------------------------------------
    def add_calendar_features(self) -> pd.DataFrame:
        """Adds weekend flag, festival flag, and cyclical month/day encodings."""
        df = self.df.copy()

        df["Is_Weekend"] = df["Day_of_Week"].isin([5, 6]).astype(int)

        festival_pairs = set(FESTIVAL_DATES)
        df["Is_Festival_Season"] = df["Date"].apply(
            lambda d: (d.month, d.day) in festival_pairs
        ).astype(int)

        # Cyclical encodings so the model understands Dec -> Jan wraps around,
        # instead of treating month 12 and month 1 as far apart numerically
        df["Month_sin"] = np.sin(2 * np.pi * df["Month"] / 12)
        df["Month_cos"] = np.cos(2 * np.pi * df["Month"] / 12)
        df["DayOfWeek_sin"] = np.sin(2 * np.pi * df["Day_of_Week"] / 7)
        df["DayOfWeek_cos"] = np.cos(2 * np.pi * df["Day_of_Week"] / 7)

        self.df = df
        logger.info("Added calendar features: Is_Weekend, Is_Festival_Season, cyclical encodings.")
        return self.df

    # ------------------------------------------------------------------
    # LAG FEATURES
    # ------------------------------------------------------------------
    def add_lag_features(self, lags: list[int] = LAG_DAYS) -> pd.DataFrame:
        """
        Adds Sales_lag_N columns per Store_ID + Product_ID group.
        Computed within each group so Store A's history never leaks into
        Store B's lag values.
        """
        df = self.df.copy()
        group_cols = ["Store_ID", "Product_ID"]

        for lag in lags:
            col_name = f"Sales_lag_{lag}"
            df[col_name] = df.groupby(group_cols, observed=True)["Sales"].shift(lag)

        self.df = df
        logger.info("Added lag features for lags: %s", lags)
        return self.df

    # ------------------------------------------------------------------
    # ROLLING STATISTICS
    # ------------------------------------------------------------------
    def add_rolling_features(self, windows: list[int] = ROLLING_WINDOWS) -> pd.DataFrame:
        """
        Adds rolling mean and rolling std of Sales per Store_ID + Product_ID
        group. Uses shift(1) before rolling so the current day's own Sales
        value never leaks into its own rolling statistic.
        """
        df = self.df.copy()
        group_cols = ["Store_ID", "Product_ID"]

        shifted_sales = df.groupby(group_cols, observed=True)["Sales"].shift(1)

        for window in windows:
            mean_col = f"Sales_rolling_mean_{window}"
            std_col = f"Sales_rolling_std_{window}"

            df[mean_col] = shifted_sales.groupby(
                [df["Store_ID"], df["Product_ID"]]
            ).transform(lambda s: s.rolling(window, min_periods=1).mean())

            df[std_col] = shifted_sales.groupby(
                [df["Store_ID"], df["Product_ID"]]
            ).transform(lambda s: s.rolling(window, min_periods=1).std())

        self.df = df
        logger.info("Added rolling mean/std features for windows: %s", windows)
        return self.df

    # ------------------------------------------------------------------
    # ENCODING
    # ------------------------------------------------------------------
    def encode_categoricals(self, fit: bool = True) -> pd.DataFrame:
        """
        Label-encodes categorical columns and persists the encoders to disk
        so the exact same mapping can be reused at inference/forecast time.
        """
        df = self.df.copy()

        for col in self.CATEGORICAL_COLS:
            if fit:
                encoder = LabelEncoder()
                df[f"{col}_encoded"] = encoder.fit_transform(df[col].astype(str))
                self.encoders[col] = encoder
            else:
                encoder = self.encoders[col]
                df[f"{col}_encoded"] = encoder.transform(df[col].astype(str))

        if fit:
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            joblib.dump(self.encoders, ENCODERS_PATH)
            logger.info("Fitted and saved label encoders to %s", ENCODERS_PATH)

        self.df = df
        return self.df

    # ------------------------------------------------------------------
    # SCALING
    # ------------------------------------------------------------------
    def scale_numeric(self, fit: bool = True) -> pd.DataFrame:
        """
        Scales Price and Discount with StandardScaler (mean 0, std 1).
        Sales itself is intentionally NOT scaled here — tree-based models
        (LightGBM) don't need it and statistical models (ARIMA/Prophet/ETS)
        expect Sales in its original units for interpretable forecasts.
        """
        df = self.df.copy()

        if fit:
            self.scaler = StandardScaler()
            df[[f"{c}_scaled" for c in self.SCALE_COLS]] = self.scaler.fit_transform(
                df[self.SCALE_COLS]
            )
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            joblib.dump(self.scaler, SCALER_PATH)
            logger.info("Fitted and saved feature scaler to %s", SCALER_PATH)
        else:
            df[[f"{c}_scaled" for c in self.SCALE_COLS]] = self.scaler.transform(
                df[self.SCALE_COLS]
            )

        self.df = df
        return self.df

    # ------------------------------------------------------------------
    # PIPELINE
    # ------------------------------------------------------------------
    def run(self) -> pd.DataFrame:
        """Runs the full feature engineering pipeline end to end."""
        self.load()
        self.add_calendar_features()
        self.add_lag_features()
        self.add_rolling_features()
        self.encode_categoricals(fit=True)
        self.scale_numeric(fit=True)

        # Rows at the very start of each Store+Product series will have
        # NaN lag/rolling features (no history yet) — this is expected and
        # handled explicitly rather than silently dropped, since a naive
        # global dropna() would remove valid early rows from OTHER groups too.
        n_before = len(self.df)
        self.df = self.df.dropna(
            subset=[c for c in self.df.columns if c.startswith("Sales_lag_")
                    or c.startswith("Sales_rolling_")]
        )
        n_after = len(self.df)
        logger.info(
            "Dropped %d warm-up rows with no lag/rolling history (%d -> %d)",
            n_before - n_after, n_before, n_after,
        )

        FEATURE_ENGINEERED_FILE.parent.mkdir(parents=True, exist_ok=True)
        self.df.to_csv(FEATURE_ENGINEERED_FILE, index=False)
        logger.info("Feature-engineered dataset saved to %s", FEATURE_ENGINEERED_FILE)

        return self.df


def main():
    engineer = FeatureEngineer()
    df = engineer.run()

    print(f"\n✅ Feature engineering complete: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"📁 Saved to: {FEATURE_ENGINEERED_FILE}")
    print(f"🔐 Encoders saved to: {ENCODERS_PATH}")
    print(f"🔐 Scaler saved to: {SCALER_PATH}")
    print("\nNew feature columns:")
    new_cols = [c for c in df.columns if any(
        c.startswith(p) for p in
        ["Sales_lag_", "Sales_rolling_", "Is_Weekend", "Is_Festival_Season",
         "Month_", "DayOfWeek_", "_encoded", "_scaled"]
    )]
    print(new_cols)


if __name__ == "__main__":
    main()