"""
src/visualization.py
======================
Visualization Module.

Generates the core chart set for the project report / evaluation:

    1. Actual vs Forecast, with 80%/95% confidence bands overlaid
    2. Monthly sales trend (aggregate)
    3. Yearly sales trend (aggregate)
    4. Category-wise sales comparison
    5. Store-wise sales comparison
    6. Correlation heatmap of numeric features

All charts are saved as PNG files under reports/figures/ so they can be
dropped straight into a report or README.

Run directly:
    python src/visualization.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless backend, safe for scripts without a display
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import (
    FEATURE_ENGINEERED_FILE,
    FORECAST_OUTPUT_FILE,
    REPORTS_DIR,
    get_logger,
)

logger = get_logger(__name__)

FIGURES_DIR = REPORTS_DIR / "figures"
sns.set_theme(style="whitegrid")


class SalesVisualizer:
    """
    Produces and saves the standard chart set used for EDA and forecast
    reporting: trend charts, category/store comparisons, a correlation
    heatmap, and actual-vs-forecast plots with confidence bands.
    """

    def __init__(
        self,
        features_path: Path = FEATURE_ENGINEERED_FILE,
        forecast_path: Path = FORECAST_OUTPUT_FILE,
    ):
        self.features_path = features_path
        self.forecast_path = forecast_path
        self.df: pd.DataFrame | None = None
        self.forecast_df: pd.DataFrame | None = None

        FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # LOADING
    # ------------------------------------------------------------------
    def load(self):
        logger.info("Loading historical data from %s", self.features_path)
        self.df = pd.read_csv(self.features_path, parse_dates=["Date"])

        if self.forecast_path.exists():
            logger.info("Loading forecast data from %s", self.forecast_path)
            self.forecast_df = pd.read_csv(self.forecast_path, parse_dates=["Date"])
        else:
            logger.warning("No forecast file found at %s; forecast plots will be skipped.", self.forecast_path)
            self.forecast_df = None

    # ------------------------------------------------------------------
    # 1. ACTUAL VS FORECAST WITH CONFIDENCE BANDS
    # ------------------------------------------------------------------
    def plot_actual_vs_forecast(self, store_id: str, product_id: str, history_days: int = 90):
        """
        Plots recent actual sales for one Store+Product series, followed
        by its forecast with 80% (darker band) and 95% (lighter band)
        confidence intervals overlaid.
        """
        if self.forecast_df is None:
            logger.warning("Skipping actual-vs-forecast plot: no forecast data loaded.")
            return None

        history = self.df[
            (self.df["Store_ID"] == store_id) & (self.df["Product_ID"] == product_id)
        ].sort_values("Date").tail(history_days)

        future = self.forecast_df[
            (self.forecast_df["Store_ID"] == store_id) & (self.forecast_df["Product_ID"] == product_id)
        ].sort_values("Date")

        if history.empty or future.empty:
            logger.warning("No data found for %s / %s; skipping plot.", store_id, product_id)
            return None

        fig, ax = plt.subplots(figsize=(12, 6))

        ax.plot(history["Date"], history["Sales"], label="Actual (recent history)",
                color="#2c3e50", linewidth=1.8)
        ax.plot(future["Date"], future["Predicted_Sales"], label="Forecast",
                color="#e67e22", linewidth=1.8, linestyle="--")

        ax.fill_between(future["Date"], future["Lower_95"], future["Upper_95"],
                         color="#e67e22", alpha=0.15, label="95% interval")
        ax.fill_between(future["Date"], future["Lower_80"], future["Upper_80"],
                         color="#e67e22", alpha=0.30, label="80% interval")

        ax.set_title(f"Actual vs Forecast — {store_id} / {product_id}", fontsize=14, weight="bold")
        ax.set_xlabel("Date")
        ax.set_ylabel("Sales (units)")
        ax.legend(loc="upper left")
        fig.autofmt_xdate()

        out_path = FIGURES_DIR / f"actual_vs_forecast_{store_id}_{product_id}.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)

        logger.info("Saved actual-vs-forecast plot to %s", out_path)
        return out_path

    # ------------------------------------------------------------------
    # 2. MONTHLY TREND
    # ------------------------------------------------------------------
    def plot_monthly_trend(self):
        monthly = self.df.groupby(
            self.df["Date"].dt.to_period("M"), observed=True
        )["Sales"].sum()
        monthly.index = monthly.index.to_timestamp()

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(monthly.index, monthly.values, color="#2980b9", marker="o", markersize=3)
        ax.set_title("Monthly Sales Trend (All Stores, All Products)", fontsize=14, weight="bold")
        ax.set_xlabel("Month")
        ax.set_ylabel("Total Sales (units)")
        fig.autofmt_xdate()

        out_path = FIGURES_DIR / "monthly_trend.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        logger.info("Saved monthly trend plot to %s", out_path)
        return out_path

    # ------------------------------------------------------------------
    # 3. YEARLY TREND
    # ------------------------------------------------------------------
    def plot_yearly_trend(self):
        yearly = self.df.groupby("Year", observed=True)["Sales"].sum()

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(yearly.index.astype(str), yearly.values, color="#27ae60")
        ax.set_title("Yearly Sales Trend", fontsize=14, weight="bold")
        ax.set_xlabel("Year")
        ax.set_ylabel("Total Sales (units)")

        out_path = FIGURES_DIR / "yearly_trend.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        logger.info("Saved yearly trend plot to %s", out_path)
        return out_path

    # ------------------------------------------------------------------
    # 4. CATEGORY-WISE SALES
    # ------------------------------------------------------------------
    def plot_category_wise_sales(self):
        category_sales = (
            self.df.groupby("Product_Category", observed=True)["Sales"]
            .sum().sort_values(ascending=False)
        )

        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(x=category_sales.values, y=category_sales.index, hue=category_sales.index,
                    ax=ax, palette="viridis", legend=False)
        ax.set_title("Total Sales by Product Category", fontsize=14, weight="bold")
        ax.set_xlabel("Total Sales (units)")
        ax.set_ylabel("Product Category")

        out_path = FIGURES_DIR / "category_wise_sales.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        logger.info("Saved category-wise sales plot to %s", out_path)
        return out_path

    # ------------------------------------------------------------------
    # 5. STORE-WISE SALES
    # ------------------------------------------------------------------
    def plot_store_wise_sales(self):
        store_sales = (
            self.df.groupby(["Store_ID", "Store_Location"], observed=True)["Sales"]
            .sum().reset_index().sort_values("Sales", ascending=False)
        )
        labels = store_sales["Store_ID"] + " (" + store_sales["Store_Location"] + ")"

        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(x=store_sales["Sales"], y=labels, hue=labels, ax=ax, palette="mako", legend=False)
        ax.set_title("Total Sales by Store", fontsize=14, weight="bold")
        ax.set_xlabel("Total Sales (units)")
        ax.set_ylabel("Store")

        out_path = FIGURES_DIR / "store_wise_sales.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        logger.info("Saved store-wise sales plot to %s", out_path)
        return out_path

    # ------------------------------------------------------------------
    # 6. CORRELATION HEATMAP
    # ------------------------------------------------------------------
    def plot_correlation_heatmap(self):
        numeric_cols = [
            "Sales", "Price", "Discount", "Promotion", "Holiday",
            "Is_Weekend", "Is_Festival_Season",
            "Sales_lag_1", "Sales_lag_7", "Sales_rolling_mean_7", "Sales_rolling_std_7",
        ]
        available_cols = [c for c in numeric_cols if c in self.df.columns]
        corr = self.df[available_cols].corr()

        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax,
                    square=True, linewidths=0.5)
        ax.set_title("Correlation Heatmap — Key Features", fontsize=14, weight="bold")

        out_path = FIGURES_DIR / "correlation_heatmap.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        logger.info("Saved correlation heatmap to %s", out_path)
        return out_path

    # ------------------------------------------------------------------
    # PIPELINE
    # ------------------------------------------------------------------
    def run(self, sample_store: str | None = None, sample_product: str | None = None):
        """Generates the full chart set. If sample_store/product are not
        given, picks the highest-volume series automatically."""
        self.load()

        if sample_store is None or sample_product is None:
            top_series = (
                self.df.groupby(["Store_ID", "Product_ID"], observed=True)["Sales"]
                .sum().idxmax()
            )
            sample_store, sample_product = top_series
            logger.info("No series specified; using highest-volume series: %s / %s",
                        sample_store, sample_product)

        outputs = {
            "actual_vs_forecast": self.plot_actual_vs_forecast(sample_store, sample_product),
            "monthly_trend": self.plot_monthly_trend(),
            "yearly_trend": self.plot_yearly_trend(),
            "category_wise_sales": self.plot_category_wise_sales(),
            "store_wise_sales": self.plot_store_wise_sales(),
            "correlation_heatmap": self.plot_correlation_heatmap(),
        }
        return outputs


def main():
    visualizer = SalesVisualizer()
    outputs = visualizer.run()

    print("\n✅ Visualization complete. Saved figures:")
    for name, path in outputs.items():
        status = path if path else "skipped (no data)"
        print(f"  {name}: {status}")


if __name__ == "__main__":
    main()