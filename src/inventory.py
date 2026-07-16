"""
src/inventory.py
==================
Inventory Recommendation Module.

Converts the forecast output (src/forecast.py) into actionable inventory
planning numbers per Store_ID + Product_ID:

    - Expected Demand      : total forecasted units over the horizon
    - Safety Stock         : buffer to absorb demand variability during
                             the supplier lead time, sized using the
                             forecast's own prediction-interval spread
                             (so periods of higher forecast uncertainty
                             correctly get a larger safety buffer)
    - Reorder Point        : the inventory level at which a new order
                             should be placed (expected demand during
                             lead time + safety stock)
    - Buffer Stock         : an additional cushion for festival/promotion
                             spikes, since normal safety stock is sized
                             for average variability, not the specific
                             upside of a known upcoming festival window

Formulas (standard inventory theory):
    Safety Stock   = Z * sigma_demand * sqrt(Lead_Time_Days)
    Reorder Point  = (Avg_Daily_Demand * Lead_Time_Days) + Safety_Stock
    Buffer Stock   = extra stock sized to the festival-day demand uplift
                     within the lead time window, if any festival falls
                     within it

Run directly:
    python src/inventory.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import (
    FORECAST_OUTPUT_FILE,
    INVENTORY_OUTPUT_FILE,
    SERVICE_LEVEL_Z,
    LEAD_TIME_DAYS,
    get_logger,
)

logger = get_logger(__name__)


class InventoryPlanner:
    """
    Builds inventory recommendations (expected demand, safety stock,
    reorder point, buffer stock) from a forecast output dataframe.
    """

    def __init__(
        self,
        forecast_path: Path = FORECAST_OUTPUT_FILE,
        service_level_z: float = SERVICE_LEVEL_Z,
        lead_time_days: int = LEAD_TIME_DAYS,
    ):
        self.forecast_path = forecast_path
        self.z = service_level_z
        self.lead_time_days = lead_time_days
        self.forecast_df: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    # LOADING
    # ------------------------------------------------------------------
    def load(self) -> pd.DataFrame:
        try:
            logger.info("Loading forecast output from %s", self.forecast_path)
            df = pd.read_csv(self.forecast_path, parse_dates=["Date"])
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Could not find {self.forecast_path}. Run src/forecast.py first."
            ) from exc

        self.forecast_df = df
        logger.info("Loaded forecast: %d rows across %d series",
                    len(df), df[["Store_ID", "Product_ID"]].drop_duplicates().shape[0])
        return df

    # ------------------------------------------------------------------
    # PER-SERIES INVENTORY CALCULATION
    # ------------------------------------------------------------------
    def _plan_one_series(self, group: pd.DataFrame, horizon_days: int) -> dict:
        """Computes inventory metrics for one Store_ID + Product_ID series."""
        window = group[group["Horizon_Step"] <= horizon_days].sort_values("Horizon_Step")

        expected_demand = window["Predicted_Sales"].sum()
        avg_daily_demand = window["Predicted_Sales"].mean()

        # Demand variability: use the forecast's own 95% interval half-width,
        # converted back to an implied daily std dev, so days the model is
        # less confident about correctly inflate the safety stock.
        implied_daily_std = (
            (window["Upper_95"] - window["Predicted_Sales"]) / 1.96
        ).mean()

        lead_time_window = window[window["Horizon_Step"] <= self.lead_time_days]
        lead_time_demand = lead_time_window["Predicted_Sales"].sum()

        safety_stock = self.z * implied_daily_std * np.sqrt(self.lead_time_days)
        reorder_point = lead_time_demand + safety_stock

        # Buffer stock: extra cushion if the demand within the lead-time
        # window is notably above the series' average daily demand
        # (a simple, explainable proxy for "a festival/promo is coming").
        lead_time_avg = lead_time_window["Predicted_Sales"].mean() if len(lead_time_window) else 0
        uplift_ratio = (lead_time_avg / avg_daily_demand) if avg_daily_demand > 0 else 1.0
        buffer_stock = max(0.0, (uplift_ratio - 1.0)) * lead_time_demand

        return {
            "Store_ID": group["Store_ID"].iloc[0],
            "Product_ID": group["Product_ID"].iloc[0],
            "Product_Category": group["Product_Category"].iloc[0],
            "Store_Location": group["Store_Location"].iloc[0],
            "Forecast_Horizon_Days": horizon_days,
            "Expected_Demand": round(expected_demand, 1),
            "Avg_Daily_Demand": round(avg_daily_demand, 2),
            "Lead_Time_Days": self.lead_time_days,
            "Lead_Time_Demand": round(lead_time_demand, 1),
            "Safety_Stock": round(safety_stock, 1),
            "Reorder_Point": round(reorder_point, 1),
            "Buffer_Stock": round(buffer_stock, 1),
            "Recommended_Order_Qty": round(reorder_point + buffer_stock, 1),
        }

    # ------------------------------------------------------------------
    # PIPELINE
    # ------------------------------------------------------------------
    def run(self, horizon_days: int = 30) -> pd.DataFrame:
        """
        Builds the inventory recommendation table for every series in
        the forecast output, using the first `horizon_days` of each
        series' forecast (default 30 days, a typical planning window).
        """
        self.load()

        recommendations = []
        for (store_id, product_id), group in self.forecast_df.groupby(
            ["Store_ID", "Product_ID"], observed=True
        ):
            rec = self._plan_one_series(group, horizon_days)
            recommendations.append(rec)

        result = pd.DataFrame(recommendations).sort_values(
            "Recommended_Order_Qty", ascending=False
        ).reset_index(drop=True)

        INVENTORY_OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(INVENTORY_OUTPUT_FILE, index=False)
        logger.info("Inventory recommendations saved to %s", INVENTORY_OUTPUT_FILE)

        return result


def main():
    planner = InventoryPlanner()
    result = planner.run(horizon_days=30)

    print(f"\n✅ Inventory planning complete: {result.shape[0]} series planned")
    print(f"📁 Saved to: {INVENTORY_OUTPUT_FILE}")
    print(f"\nAssumptions: Lead_Time_Days={planner.lead_time_days}, "
          f"Service_Level_Z={planner.z} (~95% service level)")
    print("\nTop 5 series by recommended order quantity:")
    print(result.head(5).to_string(index=False))


if __name__ == "__main__":
    main()