"""
src/preprocessing.py
======================
Data Preprocessing Module.

Takes the raw synthetic (or real) sales dataset and produces a clean,
analysis-ready dataset:

    - Fixes dtypes (Date parsing, categorical columns)
    - Removes exact duplicate rows
    - Handles missing values (per-column strategy, not blanket dropna)
    - Detects and caps outliers using the IQR method (per Store+Product
      series, since a "normal" sales value for Electronics is an outlier
      for Groceries)
    - Runs stationarity tests (ADF, KPSS) on the aggregate daily series
      and reports whether differencing is required
    - Saves the cleaned dataset to data/processed/

Run directly:
    python src/preprocessing.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import (
    RAW_SALES_FILE,
    PROCESSED_SALES_FILE,
    get_logger,
)

logger = get_logger(__name__)


class SalesPreprocessor:
    """
    Cleans a raw sales dataframe: dtypes, duplicates, missing values,
    outliers, and stationarity diagnostics.
    """

    def __init__(self, raw_path: Path = RAW_SALES_FILE):
        self.raw_path = raw_path
        self.df: pd.DataFrame | None = None
        self.report: dict = {}

    # ------------------------------------------------------------------
    # LOADING
    # ------------------------------------------------------------------
    def load(self) -> pd.DataFrame:
        """Loads the raw CSV and parses dtypes."""
        try:
            logger.info("Loading raw dataset from %s", self.raw_path)
            df = pd.read_csv(self.raw_path)
        except FileNotFoundError as exc:
            logger.error("Raw dataset not found at %s", self.raw_path)
            raise FileNotFoundError(
                f"Could not find {self.raw_path}. Run src/generate_dataset.py first."
            ) from exc

        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

        categorical_cols = [
            "Store_ID", "Store_Location", "Product_ID", "Product_Category",
        ]
        for col in categorical_cols:
            df[col] = df[col].astype("category")

        numeric_cols = ["Sales", "Price", "Discount", "Promotion", "Holiday",
                         "Day_of_Week", "Month", "Year"]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        self.df = df
        logger.info("Loaded dataset shape: %s", df.shape)
        return df

    # ------------------------------------------------------------------
    # DUPLICATES
    # ------------------------------------------------------------------
    def remove_duplicates(self) -> pd.DataFrame:
        """Drops exact duplicate rows and logs how many were removed."""
        before = len(self.df)
        self.df = self.df.drop_duplicates()
        after = len(self.df)
        removed = before - after
        self.report["duplicates_removed"] = removed
        logger.info("Removed %d duplicate rows (%d -> %d)", removed, before, after)
        return self.df

    # ------------------------------------------------------------------
    # MISSING VALUES
    # ------------------------------------------------------------------
    def handle_missing_values(self) -> pd.DataFrame:
        """
        Column-specific missing value strategy:
          - Sales: filled with the median Sales for that Store+Product
            (a global median would blur very different product categories)
          - Price: forward/backward filled within each Product_ID
            (price is stable day to day for the same product)
          - Discount: missing means "no discount that day" -> fill with 0
          - Store_Location: mapped back from Store_ID (deterministic,
            since each Store_ID always maps to one location)
        """
        df = self.df.copy()
        missing_before = df.isna().sum()
        logger.info("Missing values before cleaning:\n%s", missing_before[missing_before > 0])

        # Store_Location: rebuild from a Store_ID -> Location lookup
        location_map = (
            df.dropna(subset=["Store_Location"])
              .groupby("Store_ID", observed=True)["Store_Location"]
              .first()
        )
        df["Store_Location"] = df["Store_Location"].fillna(
            df["Store_ID"].map(location_map)
        )

        # Sales: median per Store_ID + Product_ID group
        df["Sales"] = df.groupby(
            ["Store_ID", "Product_ID"], observed=True
        )["Sales"].transform(lambda s: s.fillna(s.median()))
        # Fallback for any group that was entirely NaN
        df["Sales"] = df["Sales"].fillna(df["Sales"].median())

        # Price: forward/backward fill within each product's own price history
        df = df.sort_values("Date")
        df["Price"] = df.groupby("Product_ID", observed=True)["Price"].transform(
            lambda s: s.ffill().bfill()
        )
        df["Price"] = df["Price"].fillna(df["Price"].median())

        # Discount: missing = no discount
        df["Discount"] = df["Discount"].fillna(0.0)

        missing_after = df.isna().sum()
        self.report["missing_before"] = missing_before.to_dict()
        self.report["missing_after"] = missing_after.to_dict()
        logger.info("Missing values after cleaning:\n%s", missing_after[missing_after > 0])

        self.df = df
        return self.df

    # ------------------------------------------------------------------
    # OUTLIERS
    # ------------------------------------------------------------------
    def handle_outliers(self, method: str = "cap") -> pd.DataFrame:
        """
        Detects outliers in Sales using the IQR method, computed
        separately per Store_ID + Product_ID group (a store/product's
        own historical spread defines what's "normal" for it).

        method="cap"  -> clip values to [lower_bound, upper_bound] (default)
        method="flag" -> keep values but add an Is_Outlier column
        """
        df = self.df.copy()

        def iqr_bounds(series: pd.Series):
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1
            lower = max(0, q1 - 1.5 * iqr)
            upper = q3 + 1.5 * iqr
            return lower, upper

        bounds = df.groupby(
            ["Store_ID", "Product_ID"], observed=True
        )["Sales"].apply(iqr_bounds)

        lower_map = df.groupby(["Store_ID", "Product_ID"], observed=True)["Sales"].transform(
            lambda s: iqr_bounds(s)[0]
        )
        upper_map = df.groupby(["Store_ID", "Product_ID"], observed=True)["Sales"].transform(
            lambda s: iqr_bounds(s)[1]
        )

        is_outlier = (df["Sales"] < lower_map) | (df["Sales"] > upper_map)
        n_outliers = int(is_outlier.sum())
        self.report["outliers_detected"] = n_outliers
        logger.info("Detected %d outlier rows in Sales (IQR method).", n_outliers)

        if method == "cap":
            df["Sales"] = df["Sales"].clip(lower=lower_map, upper=upper_map)
            logger.info("Outliers capped to their group's IQR bounds.")
        elif method == "flag":
            df["Is_Outlier"] = is_outlier
            logger.info("Outliers flagged in new 'Is_Outlier' column (not removed).")
        else:
            raise ValueError("method must be 'cap' or 'flag'")

        self.df = df
        return self.df

    # ------------------------------------------------------------------
    # STATIONARITY DIAGNOSTICS
    # ------------------------------------------------------------------
    def check_stationarity(self, series: pd.Series | None = None) -> dict:
        """
        Runs ADF (null: non-stationary) and KPSS (null: stationary) on
        the aggregate daily sales series (summed across all stores/products
        unless a specific series is passed in).

        Returns a dict report and logs whether differencing looks required.
        """
        if series is None:
            daily = self.df.groupby("Date", observed=True)["Sales"].sum().sort_index()
        else:
            daily = series.sort_index()

        adf_stat, adf_pvalue, *_ = adfuller(daily.dropna(), autolag="AIC")

        try:
            kpss_stat, kpss_pvalue, *_ = kpss(daily.dropna(), regression="c", nlags="auto")
        except Exception as exc:  # kpss can throw on edge cases with short/flat series
            logger.warning("KPSS test failed (%s); continuing with ADF result only.", exc)
            kpss_stat, kpss_pvalue = np.nan, np.nan

        adf_stationary = adf_pvalue < 0.05
        kpss_stationary = (kpss_pvalue > 0.05) if not np.isnan(kpss_pvalue) else None

        differencing_required = not adf_stationary

        result = {
            "adf_statistic": adf_stat,
            "adf_pvalue": adf_pvalue,
            "adf_conclusion": "stationary" if adf_stationary else "non-stationary",
            "kpss_statistic": kpss_stat,
            "kpss_pvalue": kpss_pvalue,
            "kpss_conclusion": (
                "stationary" if kpss_stationary else "non-stationary"
                if kpss_stationary is not None else "inconclusive"
            ),
            "differencing_required": differencing_required,
        }

        self.report["stationarity"] = result
        logger.info("Stationarity check: %s", result)
        return result

    # ------------------------------------------------------------------
    # PIPELINE
    # ------------------------------------------------------------------
    def run(self, outlier_method: str = "cap") -> pd.DataFrame:
        """Runs the full preprocessing pipeline end to end."""
        self.load()
        self.remove_duplicates()
        self.handle_missing_values()
        self.handle_outliers(method=outlier_method)
        self.check_stationarity()

        self.df = self.df.sort_values(
            ["Date", "Store_ID", "Product_ID"]
        ).reset_index(drop=True)

        PROCESSED_SALES_FILE.parent.mkdir(parents=True, exist_ok=True)
        self.df.to_csv(PROCESSED_SALES_FILE, index=False)
        logger.info("Processed dataset saved to %s", PROCESSED_SALES_FILE)

        return self.df


def main():
    preprocessor = SalesPreprocessor()
    df = preprocessor.run()

    print(f"\n✅ Preprocessing complete: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"📁 Saved to: {PROCESSED_SALES_FILE}")
    print("\nDuplicates removed:", preprocessor.report.get("duplicates_removed"))
    print("Outliers detected (IQR):", preprocessor.report.get("outliers_detected"))
    print("\nStationarity report:")
    for k, v in preprocessor.report.get("stationarity", {}).items():
        print(f"  {k}: {v}")
    print("\nRemaining missing values:")
    print(df.isna().sum())


if __name__ == "__main__":
    main()