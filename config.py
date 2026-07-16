"""
config.py
==========
Central configuration file for the TimeSeriesForecasting project.

Every module (preprocessing, feature engineering, training, forecasting,
evaluation, inventory, visualization, and the Streamlit app) imports
constants from here instead of hardcoding paths or magic numbers.
Keeping configuration in one place makes the project reproducible and
easy to hand off / evaluate.
"""

import os
import logging
from pathlib import Path

# ------------------------------------------------------------------
# BASE PATHS
# ------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
LOGS_DIR = BASE_DIR / "logs"

# Ensure directories exist even on a fresh clone
for _dir in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR, LOGS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------
# FILE NAMES
# ------------------------------------------------------------------
RAW_SALES_FILE = RAW_DATA_DIR / "sales_data_raw.csv"
PROCESSED_SALES_FILE = PROCESSED_DATA_DIR / "sales_data_processed.csv"
FEATURE_ENGINEERED_FILE = PROCESSED_DATA_DIR / "sales_data_features.csv"

MODEL_COMPARISON_FILE = REPORTS_DIR / "model_comparison.csv"
FORECAST_OUTPUT_FILE = REPORTS_DIR / "forecast_output.csv"
INVENTORY_OUTPUT_FILE = REPORTS_DIR / "inventory_recommendation.csv"

# ------------------------------------------------------------------
# SYNTHETIC DATASET GENERATION SETTINGS
# ------------------------------------------------------------------
RANDOM_SEED = 42

DATASET_START_DATE = "2022-01-01"
DATASET_END_DATE = "2024-12-31"        # ~3 years of daily data
N_STORES = 8
N_PRODUCT_CATEGORIES = 6
N_PRODUCTS_PER_CATEGORY = 6            # -> 36 unique products
MIN_TOTAL_ROWS = 250_000               # hard requirement from spec

STORE_LOCATIONS = [
    "Delhi", "Mumbai", "Bangalore", "Chennai",
    "Kolkata", "Hyderabad", "Pune", "Ahmedabad",
]

PRODUCT_CATEGORIES = [
    "Groceries", "Electronics", "Apparel",
    "Home & Kitchen", "Beauty & Personal Care", "Beverages",
]

# Indian festivals / holidays used to inject demand spikes (month, day)
FESTIVAL_DATES = [
    (1, 26),   # Republic Day
    (3, 8),    # Holi (approx, varies yearly but fixed here for simplicity)
    (8, 15),   # Independence Day
    (10, 2),   # Gandhi Jayanti
    (10, 24),  # Dussehra (approx)
    (11, 12),  # Diwali (approx)
    (12, 25),  # Christmas
]

# ------------------------------------------------------------------
# MISSING VALUE / OUTLIER INJECTION RATES (for synthetic realism)
# ------------------------------------------------------------------
MISSING_VALUE_FRACTION = 0.02   # 2% of rows get a random missing field
OUTLIER_FRACTION = 0.01         # 1% of rows get an injected outlier spike

# ------------------------------------------------------------------
# TRAIN / TEST SPLIT
# ------------------------------------------------------------------
TEST_SIZE_DAYS = 60              # hold out the last 60 days per series
FORECAST_HORIZONS = [30, 45, 60]  # days to forecast into the future
CONFIDENCE_LEVELS = [0.80, 0.95]

# ------------------------------------------------------------------
# FEATURE ENGINEERING SETTINGS
# ------------------------------------------------------------------
LAG_DAYS = [1, 7, 14, 30]
ROLLING_WINDOWS = [7, 14, 30]

# ------------------------------------------------------------------
# INVENTORY PLANNING SETTINGS
# ------------------------------------------------------------------
SERVICE_LEVEL_Z = 1.65     # z-score for ~95% service level (safety stock)
LEAD_TIME_DAYS = 5         # assumed supplier lead time

# ------------------------------------------------------------------
# MODEL TRAINING SETTINGS
# ------------------------------------------------------------------
CV_N_SPLITS = 5             # rolling-window CV folds
OPTUNA_N_TRIALS = 25

LGBM_PARAMS_DEFAULT = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "random_state": RANDOM_SEED,
}

XGB_PARAMS_DEFAULT = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 6,
    "random_state": RANDOM_SEED,
}

RF_PARAMS_DEFAULT = {
    "n_estimators": 300,
    "max_depth": 12,
    "random_state": RANDOM_SEED,
}

LSTM_LOOKBACK = 30
LSTM_EPOCHS = 25
LSTM_BATCH_SIZE = 64

# ------------------------------------------------------------------
# LOGGING SETUP
# ------------------------------------------------------------------
def get_logger(name: str) -> logging.Logger:
    """
    Returns a configured logger that writes to both console and a
    rotating log file under /logs. Call this at the top of every
    module: `logger = get_logger(__name__)`.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        # Avoid adding duplicate handlers if get_logger is called again
        return logger

    logger.setLevel(logging.INFO)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(fmt)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(LOGS_DIR / "project.log")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    return logger