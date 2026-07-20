"""Baseline empirical implementation for the TGSB allocation study.

The script applies a common after-cost accounting engine to the proposed
strategies and benchmark portfolios. It writes the preliminary performance
table, daily return and turnover records, and the wealth and drawdown figures
used in the research proposal. All signal decisions are lagged, targets apply
only to subsequent returns, and portfolio weights drift between trades.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (
    CASH_ASSET,
    CORE_BUDGETS,
    COST_RATE,
    DATA_FILE,
    DRAWDOWN_MULTIPLIERS,
    FIGURE_STRATEGIES,
    ONLINE_LEARNING_RATE,
    ONLINE_UNIFORM_ANCHOR,
    RESULTS_DIR,
    TRADING_DAYS,
    TREND_LOOKBACK,
    TREND_SKIP,
    VOLATILITY_WINDOW,
)


def load_price_panel(path: Path) -> pd.DataFrame:
    """Load and validate the adjusted-price panel."""
    if not path.exists():
        raise FileNotFoundError(f"Price file not found: {path}")

    prices = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
    required = {
        "SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF",
        "LQD", "HYG", "GLD", "VNQ", "DBC", CASH_ASSET,
    }
    missing = required.difference(prices.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if prices.index.has_duplicates:
        raise ValueError("The price index contains duplicate dates.")
    if prices.isna().any().any():
        raise ValueError("The adjusted-price panel contains missing values.")
    if (prices <= 0).any().any():
        raise ValueError("Adjusted prices must be strictly positive.")
    return prices


PRICES = load_price_panel(DATA_FILE)
RETURNS = PRICES.pct_change().dropna()
TICKERS = list(PRICES.columns)
RISK_ASSETS = [ticker for ticker in TICKERS if ticker != CASH_ASSET]
CASH_INDEX = TICKERS.index(CASH_ASSET)
EXPERT_NAMES = list(CORE_BUDGETS)


def month_ends() -> list[pd.Timestamp]:
    """Return the last observed trading date in each calendar month."""
    return list(PRICES.groupby([PRICES.index.year, PRICES.index.month]).tail(1).index)


def trend_target(
    date: pd.Timestamp,
    budget: dict[str, float],
    lookback: int = TREND_LOOKBACK,
    skip: int = TREND_SKIP,
    apply_gate: bool = True,
) -> np.ndarray:
    """Construct a strategic target using information available by ``date``."""
    weights = np.zeros(len(TICKERS))
    if not apply_gate:
        for asset, value in budget.items():
            weights[TICKERS.index(asset)] = value
        return weights

    history = PRICES.loc[:date]
    if len(history) <= lookback:
        raise ValueError("Insufficient price history for the requested trend signal.")
    momentum = history.iloc[-1 - skip] / history.iloc[-1 - lookback] - 1.0
    for asset, value in budget.items():
        if momentum[asset] > 0:
            weights[TICKERS.index(asset)] = value
        else:
            weights[CASH_INDEX] += value
    return weights


def sixty_forty_target() -> np.ndarray:
    weights = np.zeros(len(TICKERS))
    weights[TICKERS.index("SPY")] = 0.60
    weights[TICKERS.index("IEF")] = 0.40
    return weights


def equal_allocation_target() -> np.ndarray:
    weights = np.zeros(len(TICKERS))
    for asset in RISK_ASSETS:
        weights[TICKERS.index(asset)] = 1.0 / len(RISK_ASSETS)
    return weights


def inverse_volatility_target(date: pd.Timestamp) -> np.ndarray:
    volatility = (
        RETURNS.loc[:date, RISK_ASSETS]
        .tail(VOLATILITY_WINDOW)
        .std()
        .replace(0, np.nan)
    )
    inverse = (1.0 / volatility).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if inverse.sum() <= 0:
        weights = np.zeros(len(TICKERS))
        weights[CASH_INDEX] = 1.0
        return weights
    inverse /= inverse.sum()
    weights = np.zeros(len(TICKERS))
    for asset, value in inverse.items():
        weights[TICKERS.index(asset)] = value
    return weights


def time_series_momentum_target(date: pd.Timestamp) -> np.ndarray:
    history = PRICES.loc[:date]
    momentum = (
        history[RISK_ASSETS].iloc[-1 - TREND_SKIP]
        / history[RISK_ASSETS].iloc[-1 - TREND_LOOKBACK]
        - 1.0
    )
    volatility = (
        RETURNS.loc[:date, RISK_ASSETS]
        .tail(VOLATILITY_WINDOW)
        .std()
        .replace(0, np.nan)
    )
    score = (
        momentum.clip(lower=0.0) / volatility
    ).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    weights = np.zeros(len(TICKERS))
    if score.sum() <= 0:
        weights[CASH_INDEX] = 1.0
        return weights

    score /= score.sum()
    for asset, value in score.items():
        weights[TICKERS.index(asset)] = value
    return weights


def drawdown_multiplier(drawdown: float, controlled: bool) -> float:
    if not controlled:
        return 1.0
    for threshold, multiplier in DRAWDOWN_MULTIPLIERS:
        if drawdown < threshold:
            return multiplier
    raise RuntimeError("Invalid drawdown multiplier configuration.")


def scale_active_target(base_target: np.ndarray, multiplier: float) -> np.ndarray:
    target = base_target.copy()
    active = np.arange(len(target)) != CASH_INDEX
    target[active] *= multiplier
    target[CASH_INDEX] += 1.0 - target.sum()
    return target / target.sum()


@dataclass
class PortfolioState:
    """Track one strategy's after-cost path and drifted portfolio weights."""

    name: str
    weights: np.ndarray = field(
        default_factory=lambda: np.eye(1, len(TICKERS), CASH_INDEX).ravel()
    )
    wealth: float = 1.0
    high_water_mark: float = 1.0
    daily_returns: list[tuple[pd.Timestamp, float]] = field(default_factory=list)
    turnover: list[tuple[pd.Timestamp, float]] = field(default_factory=list)

    def drawdown(self) -> float:
        return max(0.0, 1.0 - self.wealth / self.high_water_mark)

    def hold_period(
        self,
        decision_date: pd.Timestamp,
        base_target: np.ndarray,
        period_returns: pd.DataFrame,
        drawdown_control: bool = False,
    ) -> np.ndarray:
        """Apply a target through one holding period with drift and costs."""
        multiplier = drawdown_multiplier(self.drawdown(), drawdown_control)
        target = scale_active_target(base_target, multiplier)
        scheduled_turnover = 0.5 * float(np.abs(target - self.weights).sum())
        total_turnover = scheduled_turnover
        self.weights = target.copy()
        realized: list[float] = []

        for step, (date, row) in enumerate(period_returns.iterrows()):
            threshold_turnover = 0.0
            next_multiplier = drawdown_multiplier(self.drawdown(), drawdown_control)
            if next_multiplier != multiplier:
                desired = scale_active_target(base_target, next_multiplier)
                threshold_turnover = 0.5 * float(np.abs(desired - self.weights).sum())
                total_turnover += threshold_turnover
                self.weights = desired
                multiplier = next_multiplier

            gross_return = float(self.weights @ row[TICKERS].values)
            trading_cost = COST_RATE * threshold_turnover
            if step == 0:
                trading_cost += COST_RATE * scheduled_turnover
            net_return = (1.0 - trading_cost) * (1.0 + gross_return) - 1.0

            self.wealth *= 1.0 + net_return
            self.high_water_mark = max(self.high_water_mark, self.wealth)
            self.daily_returns.append((date, net_return))
            realized.append(net_return)

            if 1.0 + gross_return > 0:
                self.weights = (
                    self.weights * (1.0 + row[TICKERS].values) / (1.0 + gross_return)
                )
                self.weights /= self.weights.sum()

        self.turnover.append((decision_date, total_turnover))
        return np.asarray(realized)


def run_preliminary_backtest() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the proposed policies and baseline comparator set."""
    strategy_names = [
        "TGSB",
        "D-TGSB",
        "SixtyForty",
        "StaticCore",
        "EqualBudgetMix",
        "OnlineBudget",
        "EqualAllocation",
        "InverseVolatility",
        "TimeSeriesMomentum",
    ]
    states = {name: PortfolioState(name) for name in strategy_names}
    expert_states = {name: PortfolioState(f"Expert_{name}") for name in EXPERT_NAMES}

    probabilities = np.ones(len(EXPERT_NAMES)) / len(EXPERT_NAMES)
    dates = month_ends()

    for index in range(len(dates) - 1):
        decision_date = dates[index]
        next_decision = dates[index + 1]
        if len(PRICES.loc[:decision_date]) <= TREND_LOOKBACK:
            continue

        holding_period = RETURNS[
            (RETURNS.index > decision_date) & (RETURNS.index <= next_decision)
        ]
        if holding_period.empty:
            continue

        expert_targets = np.vstack(
            [trend_target(decision_date, CORE_BUDGETS[name]) for name in EXPERT_NAMES]
        )
        target_map = {
            "TGSB": expert_targets[0],
            "D-TGSB": expert_targets[0],
            "SixtyForty": sixty_forty_target(),
            "StaticCore": trend_target(
                decision_date, CORE_BUDGETS["TGSB"], apply_gate=False
            ),
            "EqualBudgetMix": expert_targets.mean(axis=0),
            "OnlineBudget": probabilities @ expert_targets,
            "EqualAllocation": equal_allocation_target(),
            "InverseVolatility": inverse_volatility_target(decision_date),
            "TimeSeriesMomentum": time_series_momentum_target(decision_date),
        }

        for name, target in target_map.items():
            states[name].hold_period(
                decision_date,
                target,
                holding_period,
                drawdown_control=(name == "D-TGSB"),
            )

        monthly_utilities = []
        for expert_index, name in enumerate(EXPERT_NAMES):
            expert_returns = expert_states[name].hold_period(
                decision_date, expert_targets[expert_index], holding_period
            )
            monthly_utilities.append(
                math.log(max(1e-9, float(np.prod(1.0 + expert_returns))))
            )

        utility = np.asarray(monthly_utilities)
        standardized = (utility - utility.mean()) / (utility.std() + 1e-12)
        probabilities *= np.exp(ONLINE_LEARNING_RATE * standardized)
        probabilities /= probabilities.sum()
        probabilities = (
            (1.0 - ONLINE_UNIFORM_ANCHOR) * probabilities
            + ONLINE_UNIFORM_ANCHOR / len(EXPERT_NAMES)
        )
        probabilities /= probabilities.sum()

    daily = pd.DataFrame(
        {
            name: pd.Series(dict(state.daily_returns)).sort_index()
            for name, state in states.items()
        }
    ).dropna(how="all").fillna(0.0)
    turnover = pd.DataFrame(
        {
            name: pd.Series(dict(state.turnover)).sort_index()
            for name, state in states.items()
        }
    ).fillna(0.0)
    return daily, turnover


def calculate_metrics(
    returns: pd.Series, cash_returns: pd.Series, turnover: pd.Series
) -> dict[str, float]:
    """Calculate the performance and implementation measures used in the report."""
    wealth = (1.0 + returns).cumprod()
    annual_return = wealth.iloc[-1] ** (TRADING_DAYS / len(returns)) - 1.0
    annual_volatility = returns.std(ddof=1) * math.sqrt(TRADING_DAYS)
    excess = returns - cash_returns.reindex(returns.index).fillna(0.0)
    sharpe = excess.mean() / returns.std(ddof=1) * math.sqrt(TRADING_DAYS)
    downside = returns[returns < 0].std(ddof=1) * math.sqrt(TRADING_DAYS)
    sortino = excess.mean() * TRADING_DAYS / downside
    drawdown = wealth / wealth.cummax() - 1.0
    cvar_95 = -returns[returns <= returns.quantile(0.05)].mean()

    return {
        "AnnualReturn": annual_return,
        "AnnualVolatility": annual_volatility,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "MaxDrawdown": drawdown.min(),
        "Calmar": annual_return / abs(drawdown.min()),
        "CVaR95": cvar_95,
        "AverageTurnover": turnover.mean(),
        "TerminalWealth": wealth.iloc[-1],
    }


def build_performance_table(
    daily: pd.DataFrame, turnover: pd.DataFrame
) -> pd.DataFrame:
    cash_returns = RETURNS[CASH_ASSET].reindex(daily.index).fillna(0.0)
    performance = pd.DataFrame(
        {
            strategy: calculate_metrics(
                daily[strategy], cash_returns, turnover[strategy]
            )
            for strategy in daily.columns
        }
    ).T
    performance.index.name = "Strategy"
    order = [
        "TGSB",
        "D-TGSB",
        "SixtyForty",
        "StaticCore",
        "EqualBudgetMix",
        "OnlineBudget",
        "EqualAllocation",
        "InverseVolatility",
        "TimeSeriesMomentum",
    ]
    return performance.reindex(order)


def write_latex_performance_table(performance: pd.DataFrame, path: Path) -> None:
    """Write the table included directly by the LaTeX report."""
    display_names = {
        "TGSB": "TGSB",
        "D-TGSB": "D-TGSB",
        "SixtyForty": "60/40 SPY-IEF",
        "StaticCore": "Static strategic core",
        "EqualBudgetMix": "Fixed budget mix",
        "OnlineBudget": "Online budget",
        "EqualAllocation": "Equal allocation",
        "InverseVolatility": "Inverse volatility",
        "TimeSeriesMomentum": "Time-series momentum",
    }
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Preliminary full-sample performance, February 2011--December 2025}",
        r"\label{tab:prelim}",
        r"\scriptsize",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Strategy & Return & Volatility & Sharpe & MaxDD & Calmar & CVaR$_{95}$ & Turnover & Wealth\\",
        r"\midrule",
    ]
    for strategy, row in performance.iterrows():
        lines.append(
            f"{display_names[strategy]} & "
            f"{100 * row['AnnualReturn']:.2f}\\% & "
            f"{100 * row['AnnualVolatility']:.2f}\\% & "
            f"{row['Sharpe']:.3f} & "
            f"{100 * row['MaxDrawdown']:.2f}\\% & "
            f"{row['Calmar']:.3f} & "
            f"{100 * row['CVaR95']:.2f}\\% & "
            f"{100 * row['AverageTurnover']:.1f}\\% & "
            f"{row['TerminalWealth']:.3f}\\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{adjustbox}",
            r"\begin{minipage}{0.96\textwidth}\footnotesize",
            r"\textit{Notes:} Return and volatility are annualized. Sharpe uses BIL as the daily cash return. MaxDD is maximum drawdown. CVaR95 is the mean loss within the worst five percent of daily returns. Turnover is average one-way turnover per scheduled period. All figures include proportional transaction costs.",
            r"\end{minipage}",
            r"\end{table}",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_path_figure(data: pd.DataFrame, ylabel: str, path_stem: Path) -> None:
    """Save a report-ready line figure in vector and raster formats."""
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    labels = {
        "TGSB": "TGSB",
        "D-TGSB": "D-TGSB",
        "SixtyForty": "60/40",
        "StaticCore": "Static core",
        "OnlineBudget": "Online budget",
    }
    for column in data.columns:
        ax.plot(data.index, data[column], label=labels[column], linewidth=1.5)
    ax.set_xlabel("Year")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(
        path_stem.with_suffix(".pdf"),
        bbox_inches="tight",
        metadata={
            "Title": ylabel,
            "Author": "Student Group 16016",
            "Subject": "Baseline multi-asset allocation results",
            "Creator": "Matplotlib",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    fig.savefig(path_stem.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_outputs(
    daily: pd.DataFrame, turnover: pd.DataFrame, performance: pd.DataFrame
) -> None:
    """Write the tables, intermediate records, and figures used in the report."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    performance.to_csv(
        RESULTS_DIR / "preliminary_performance.csv", float_format="%.8f"
    )
    write_latex_performance_table(
        performance, RESULTS_DIR / "preliminary_performance_table.tex"
    )
    daily.rename_axis("Date").to_csv(
        RESULTS_DIR / "daily_strategy_returns.csv", float_format="%.10f"
    )
    turnover.rename_axis("DecisionDate").to_csv(
        RESULTS_DIR / "monthly_turnover.csv", float_format="%.10f"
    )

    wealth = (1.0 + daily[FIGURE_STRATEGIES]).cumprod()
    monthly_wealth = wealth.resample("ME").last().rename_axis("Date")
    monthly_wealth.to_csv(
        RESULTS_DIR / "monthly_wealth.csv", float_format="%.8f"
    )

    drawdowns = wealth / wealth.cummax() - 1.0
    monthly_drawdowns = drawdowns.resample("ME").last().rename_axis("Date")
    monthly_drawdowns.to_csv(
        RESULTS_DIR / "monthly_drawdowns.csv", float_format="%.8f"
    )

    save_path_figure(monthly_wealth, "Cumulative wealth", RESULTS_DIR / "wealth_paths")
    save_path_figure(monthly_drawdowns, "Drawdown", RESULTS_DIR / "drawdown_paths")


def main() -> None:
    daily, turnover = run_preliminary_backtest()
    performance = build_performance_table(daily, turnover)
    save_outputs(daily, turnover, performance)
    print("\nPreliminary full-sample performance\n")
    print(performance.round(4).to_string())
    print(f"\nOutputs saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
