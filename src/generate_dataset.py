"""
src/generate_dataset.py
=========================
Synthetic Sales Dataset Generator.

Since a real multi-store, multi-category retail sales dataset (2+ years,
250k+ rows) is not available, this module generates a realistic synthetic
one that mimics real-world retail behaviour:

    - Multiple stores across Indian cities
    - Multiple product categories / products
    - Long-term upward trend
    - Yearly seasonality (festive season peaks)
    - Weekly seasonality (weekend uplift)
    - Random promotions with sales-boosting effect
    - Random discounts correlated with promotions
    - Festival/holiday demand spikes
    - Gaussian random noise
    - Injected missing values (for a realistic preprocessing pipeline)
    - Injected outliers (extreme spikes/drops)
    - A handful of injected duplicate rows

Run directly:
    python src/generate_dataset.py

Output:
    data/raw/sales_data_raw.csv
"""

import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running this file directly (adds project root to sys.path)
sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import (
    RANDOM_SEED,
    DATASET_START_DATE,
    DATASET_END_DATE,
    N_STORES,
    N_PRODUCT_CATEGORIES,
    N_PRODUCTS_PER_CATEGORY,
    STORE_LOCATIONS,
    PRODUCT_CATEGORIES,
    FESTIVAL_DATES,
    MISSING_VALUE_FRACTION,
    OUTLIER_FRACTION,
    MIN_TOTAL_ROWS,
    RAW_SALES_FILE,
    get_logger,
)

logger = get_logger(__name__)


class SalesDataGenerator:
    """
    Generates a synthetic daily sales dataset for multiple stores and
    products, with realistic trend, seasonality, promotions, holidays,
    noise, missing values, outliers, and duplicates baked in.
    """

    def __init__(
        self,
        start_date: str = DATASET_START_DATE,
        end_date: str = DATASET_END_DATE,
        n_stores: int = N_STORES,
        n_categories: int = N_PRODUCT_CATEGORIES,
        n_products_per_category: int = N_PRODUCTS_PER_CATEGORY,
        seed: int = RANDOM_SEED,
    ):
        self.start_date = start_date
        self.end_date = end_date
        self.n_stores = n_stores
        self.n_categories = n_categories
        self.n_products_per_category = n_products_per_category
        self.seed = seed

        self.rng = np.random.default_rng(seed)

        self.dates = pd.date_range(start=self.start_date, end=self.end_date, freq="D")
        self.store_ids = [f"STR{str(i+1).zfill(2)}" for i in range(self.n_stores)]
        self.store_locations = {
            store_id: STORE_LOCATIONS[i % len(STORE_LOCATIONS)]
            for i, store_id in enumerate(self.store_ids)
        }

        self.categories = PRODUCT_CATEGORIES[: self.n_categories]
        self.products = self._build_product_catalog()

        logger.info(
            "SalesDataGenerator initialised: %d stores, %d products, %d days",
            self.n_stores, len(self.products), len(self.dates),
        )

    # ------------------------------------------------------------------
    # CATALOG CONSTRUCTION
    # ------------------------------------------------------------------
    def _build_product_catalog(self) -> pd.DataFrame:
        """Builds a product catalog with category, base price, and base demand."""
        records = []
        product_counter = 1
        for category in self.categories:
            # Different categories have different baseline price ranges
            price_range = self._category_price_range(category)
            for _ in range(self.n_products_per_category):
                base_price = round(self.rng.uniform(*price_range), 2)
                base_demand = self.rng.uniform(15, 80)  # avg units/day baseline
                records.append({
                    "Product_ID": f"PRD{str(product_counter).zfill(3)}",
                    "Product_Category": category,
                    "Base_Price": base_price,
                    "Base_Demand": base_demand,
                })
                product_counter += 1
        return pd.DataFrame(records)

    @staticmethod
    def _category_price_range(category: str):
        """Returns a (min, max) price range per category for realism."""
        ranges = {
            "Groceries": (20, 300),
            "Electronics": (500, 25000),
            "Apparel": (300, 3000),
            "Home & Kitchen": (200, 5000),
            "Beauty & Personal Care": (100, 1500),
            "Beverages": (20, 250),
        }
        return ranges.get(category, (50, 500))

    # ------------------------------------------------------------------
    # SIGNAL COMPONENTS
    # ------------------------------------------------------------------
    def _trend_component(self, day_index: np.ndarray) -> np.ndarray:
        """Slow upward trend over the life of the dataset (~20% growth)."""
        total_days = len(self.dates)
        growth_rate = 0.20 / total_days
        return 1.0 + growth_rate * day_index

    def _yearly_seasonality(self, day_of_year: np.ndarray) -> np.ndarray:
        """Smooth yearly sinusoidal seasonality (peaks around festive months)."""
        return 1.0 + 0.25 * np.sin(2 * np.pi * (day_of_year - 80) / 365.25)

    def _weekly_seasonality(self, day_of_week: np.ndarray) -> np.ndarray:
        """Weekend uplift (Saturday=5, Sunday=6 in pandas dayofweek)."""
        return np.where(np.isin(day_of_week, [5, 6]), 1.30, 1.0)

    def _is_festival(self, dates: pd.DatetimeIndex) -> np.ndarray:
        """Marks dates that fall on a configured festival (month, day)."""
        month_day_pairs = set(FESTIVAL_DATES)
        return np.array([(d.month, d.day) in month_day_pairs for d in dates])

    # ------------------------------------------------------------------
    # MAIN GENERATION
    # ------------------------------------------------------------------
    def generate(self) -> pd.DataFrame:
        """Builds the full long-format daily sales dataset."""
        logger.info("Generating base cross-join of dates x stores x products ...")

        n_days = len(self.dates)
        day_index = np.arange(n_days)
        day_of_week = self.dates.dayofweek.values
        day_of_year = self.dates.dayofyear.values
        is_festival_day = self._is_festival(self.dates)

        trend = self._trend_component(day_index)
        yearly = self._yearly_seasonality(day_of_year)
        weekly = self._weekly_seasonality(day_of_week)

        date_effects = pd.DataFrame({
            "Date": self.dates,
            "Day_of_Week": day_of_week,
            "Month": self.dates.month.values,
            "Year": self.dates.year.values,
            "Holiday": is_festival_day.astype(int),
            "_trend": trend,
            "_yearly": yearly,
            "_weekly": weekly,
        })

        all_frames = []
        for store_id in self.store_ids:
            store_multiplier = self.rng.uniform(0.7, 1.4)  # store-level strength
            for _, product in self.products.iterrows():
                frame = date_effects.copy()
                frame["Store_ID"] = store_id
                frame["Store_Location"] = self.store_locations[store_id]
                frame["Product_ID"] = product["Product_ID"]
                frame["Product_Category"] = product["Product_Category"]

                # Promotions: ~12% of days, independent per product/store
                promo_flags = self.rng.random(n_days) < 0.12
                frame["Promotion"] = promo_flags.astype(int)

                # Discounts correlate with promotions
                discount = np.where(
                    promo_flags,
                    self.rng.uniform(5, 40, n_days).round(1),
                    0.0,
                )
                frame["Discount"] = discount

                # Price: base price with tiny daily jitter
                price_jitter = self.rng.normal(1.0, 0.01, n_days)
                frame["Price"] = (product["Base_Price"] * price_jitter).round(2)

                # Demand signal composition
                base = product["Base_Demand"] * store_multiplier
                promo_boost = np.where(promo_flags, 1.0 + discount / 100.0, 1.0)
                festival_boost = np.where(is_festival_day, 1.6, 1.0)

                noise = self.rng.normal(1.0, 0.15, n_days)  # multiplicative noise
                demand = (
                    base
                    * frame["_trend"].values
                    * frame["_yearly"].values
                    * frame["_weekly"].values
                    * promo_boost
                    * festival_boost
                    * noise
                )
                demand = np.clip(demand, 0, None)
                frame["Sales"] = np.round(demand).astype(int)

                all_frames.append(frame)

        df = pd.concat(all_frames, ignore_index=True)
        df = df.drop(columns=["_trend", "_yearly", "_weekly"])

        logger.info("Base dataset generated with %d rows.", len(df))

        if len(df) < MIN_TOTAL_ROWS:
            logger.warning(
                "Generated %d rows, below MIN_TOTAL_ROWS=%d. "
                "Consider increasing stores/products/date range.",
                len(df), MIN_TOTAL_ROWS,
            )

        df = self._inject_missing_values(df)
        df = self._inject_outliers(df)
        df = self._inject_duplicates(df)

        # Reorder columns to match the spec
        column_order = [
            "Date", "Store_ID", "Store_Location", "Product_ID", "Product_Category",
            "Sales", "Price", "Discount", "Promotion", "Holiday",
            "Day_of_Week", "Month", "Year",
        ]
        df = df[column_order].sort_values(["Date", "Store_ID", "Product_ID"]).reset_index(drop=True)

        return df

    # ------------------------------------------------------------------
    # REALISM INJECTORS
    # ------------------------------------------------------------------
    def _inject_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Randomly nulls out values in a few numeric/categorical columns."""
        df = df.copy()
        n_rows = len(df)
        n_missing = int(n_rows * MISSING_VALUE_FRACTION)

        cols_to_null = ["Sales", "Price", "Discount", "Store_Location"]
        for col in cols_to_null:
            idx = self.rng.choice(n_rows, size=n_missing // len(cols_to_null), replace=False)
            df.loc[idx, col] = np.nan

        logger.info("Injected missing values into columns: %s", cols_to_null)
        return df

    def _inject_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Randomly injects extreme spikes/drops in Sales to simulate outliers."""
        df = df.copy()
        n_rows = len(df)
        n_outliers = int(n_rows * OUTLIER_FRACTION)
        idx = self.rng.choice(n_rows, size=n_outliers, replace=False)

        # Half spikes, half drops
        spike_idx = idx[: len(idx) // 2]
        drop_idx = idx[len(idx) // 2:]

        df.loc[spike_idx, "Sales"] = df.loc[spike_idx, "Sales"].fillna(0) * self.rng.uniform(5, 10)
        df.loc[drop_idx, "Sales"] = 0

        logger.info("Injected %d outlier rows into Sales column.", n_outliers)
        return df

    def _inject_duplicates(self, df: pd.DataFrame, n_duplicates: int = 200) -> pd.DataFrame:
        """Appends a small number of exact duplicate rows (common in raw data)."""
        dup_rows = df.sample(n=n_duplicates, random_state=self.seed)
        df_with_dupes = pd.concat([df, dup_rows], ignore_index=True)
        logger.info("Injected %d duplicate rows.", n_duplicates)
        return df_with_dupes


def main():
    """Generates the dataset and writes it to data/raw/sales_data_raw.csv."""
    generator = SalesDataGenerator()
    df = generator.generate()

    RAW_SALES_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_SALES_FILE, index=False)

    logger.info("Synthetic dataset saved to %s", RAW_SALES_FILE)
    logger.info("Final shape: %s", df.shape)
    print(f"\n✅ Dataset generated successfully: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"📁 Saved to: {RAW_SALES_FILE}")
    print("\nSample:")
    print(df.head(10))
    print("\nMissing values per column:")
    print(df.isna().sum())


if __name__ == "__main__":
    main()