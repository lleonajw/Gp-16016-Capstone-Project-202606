"""Configuration for the multi-asset allocation study."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "adjusted_prices.csv"
RESULTS_DIR = ROOT / "results"

TRADING_DAYS = 252
COST_RATE = 0.001
CASH_ASSET = "BIL"
TREND_LOOKBACK = 252
TREND_SKIP = 21
VOLATILITY_WINDOW = 126
ONLINE_LEARNING_RATE = 0.10
ONLINE_UNIFORM_ANCHOR = 0.50

CORE_BUDGETS = {
    "TGSB": {"SPY": 0.25, "QQQ": 0.15, "IEF": 0.40, "GLD": 0.20},
    "BudgetBalanced": {"SPY": 0.25, "QQQ": 0.15, "IEF": 0.30, "GLD": 0.30},
    "BudgetGold40": {"SPY": 0.25, "QQQ": 0.15, "IEF": 0.20, "GLD": 0.40},
    "BudgetBroadEq": {"SPY": 0.30, "QQQ": 0.10, "IEF": 0.30, "GLD": 0.30},
}

DRAWDOWN_MULTIPLIERS = (
    (0.05, 1.00),
    (0.10, 0.70),
    (float("inf"), 0.40),
)

FIGURE_STRATEGIES = [
    "TGSB",
    "D-TGSB",
    "SixtyForty",
    "StaticCore",
    "OnlineBudget",
]
