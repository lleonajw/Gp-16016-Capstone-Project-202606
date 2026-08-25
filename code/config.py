"""Auditable baseline configuration for the Group 16016 empirical study."""

from pathlib import Path
import math


ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "adjusted_prices.csv"
RESULTS_DIR = ROOT / "results"

TRADING_DAYS = 252
BASE_COST_RATE = 0.001
CASH_ASSET = "BIL"
TREND_LOOKBACK = 252
TREND_SKIP = 21
VOLATILITY_WINDOW = 126
ONLINE_LEARNING_RATE = 0.10
ONLINE_UNIFORM_ANCHOR = 0.50
BOOTSTRAP_REPLICATIONS = 1500
BOOTSTRAP_BLOCK_LENGTH = 21

CORE_BUDGETS = {
    "TGSB": {"SPY": 0.25, "QQQ": 0.15, "IEF": 0.40, "GLD": 0.20},
    "BudgetBalanced": {"SPY": 0.25, "QQQ": 0.15, "IEF": 0.30, "GLD": 0.30},
    "BudgetGold40": {"SPY": 0.25, "QQQ": 0.15, "IEF": 0.20, "GLD": 0.40},
    "BudgetBroadEq": {"SPY": 0.30, "QQQ": 0.10, "IEF": 0.30, "GLD": 0.30},
}

# Each tuple gives the exclusive upper drawdown bound and active-risk multiplier.
DRAWDOWN_SCHEDULE = ((0.05, 1.00), (0.10, 0.70), (math.inf, 0.40))

DRAWDOWN_SENSITIVITY_SCHEDULES = {
    "4/8 thresholds; 0.70/0.40": ((0.04, 1.00), (0.08, 0.70), (math.inf, 0.40)),
    "5/10 thresholds; 0.70/0.40": DRAWDOWN_SCHEDULE,
    "6/12 thresholds; 0.70/0.40": ((0.06, 1.00), (0.12, 0.70), (math.inf, 0.40)),
    "5/10 thresholds; 0.60/0.30": ((0.05, 1.00), (0.10, 0.60), (math.inf, 0.30)),
    "5/10 thresholds; 0.80/0.50": ((0.05, 1.00), (0.10, 0.80), (math.inf, 0.50)),
}

FIGURE_STRATEGIES = [
    "TGSB", "D-TGSB", "SixtyForty", "StaticCore", "OnlineBudget"
]
