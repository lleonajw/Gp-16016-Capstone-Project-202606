"""Run the complete Group 16016 trend-gated strategic-budget study.

All portfolio decisions are lagged.  Strategic budgets are fixed ex ante,
signals use prices available at a month end, trades occur for the following
month, and proportional costs are charged to one-way turnover.  The script
creates every table and figure-data file used by the manuscript.  This is the
single supported entry point for the empirical analysis.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from config import (
    BASE_COST_RATE,
    BOOTSTRAP_BLOCK_LENGTH,
    BOOTSTRAP_REPLICATIONS,
    CASH_ASSET,
    CORE_BUDGETS,
    DATA_FILE,
    DRAWDOWN_SCHEDULE,
    DRAWDOWN_SENSITIVITY_SCHEDULES,
    FIGURE_STRATEGIES,
    ONLINE_LEARNING_RATE,
    ONLINE_UNIFORM_ANCHOR,
    RESULTS_DIR,
    TRADING_DAYS,
    TREND_LOOKBACK,
    TREND_SKIP,
    VOLATILITY_WINDOW,
)

RESULTS = RESULTS_DIR
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
PRICES = pd.read_csv(DATA_FILE, index_col=0, parse_dates=True)
RETURNS = PRICES.pct_change().dropna()
TICKERS = list(PRICES.columns)
RISK_ASSETS = [x for x in TICKERS if x != CASH_ASSET]
CASH = CASH_ASSET
CASH_IDX = TICKERS.index(CASH)
TD = TRADING_DAYS
BASE_COST = BASE_COST_RATE
EXPERTS = list(CORE_BUDGETS)


def ensure_dirs() -> None:
    for p in (RESULTS, TABLES, FIGURES):
        p.mkdir(parents=True, exist_ok=True)


def month_ends() -> list[pd.Timestamp]:
    return list(PRICES.groupby([PRICES.index.year, PRICES.index.month]).tail(1).index)


def trend_target(date: pd.Timestamp, budget: dict[str, float],
                 lookback: int = TREND_LOOKBACK,
                 skip: int = TREND_SKIP, gate: str = "asset",
                 gated_assets: set[str] | None = None) -> np.ndarray:
    """Return a fully invested target under asset, portfolio, or no gating."""
    hist = PRICES.loc[:date]
    mom = hist.iloc[-1 - skip] / hist.iloc[-1 - lookback] - 1.0
    w = np.zeros(len(TICKERS))
    if gate == "none":
        for asset, value in budget.items():
            w[TICKERS.index(asset)] = value
        return w
    if gate == "portfolio":
        score = sum(value * mom[asset] for asset, value in budget.items())
        if score <= 0:
            w[CASH_IDX] = 1.0
            return w
        for asset, value in budget.items():
            w[TICKERS.index(asset)] = value
        return w
    for asset, value in budget.items():
        apply_gate = gated_assets is None or asset in gated_assets
        if not apply_gate or mom[asset] > 0:
            w[TICKERS.index(asset)] = value
        else:
            w[CASH_IDX] += value
    return w


def equal_weight_target() -> np.ndarray:
    """Return the equal-weight benchmark across the 12 non-cash ETFs."""
    w = np.zeros(len(TICKERS))
    for asset in RISK_ASSETS:
        w[TICKERS.index(asset)] = 1.0 / len(RISK_ASSETS)
    return w


def inverse_vol_target(date: pd.Timestamp) -> np.ndarray:
    """Return a trailing-volatility benchmark using only information at date."""
    vol = RETURNS.loc[:date, RISK_ASSETS].tail(VOLATILITY_WINDOW).std().replace(0, np.nan)
    inv = (1.0 / vol).replace([np.inf, -np.inf], np.nan).fillna(0)
    inv = inv / inv.sum()
    w = np.zeros(len(TICKERS))
    for asset, value in inv.items():
        w[TICKERS.index(asset)] = value
    return w


def tsmom_target(date: pd.Timestamp) -> np.ndarray:
    """Return the long-or-cash time-series momentum comparator target."""
    hist = PRICES.loc[:date]
    mom = hist[RISK_ASSETS].iloc[-22] / hist[RISK_ASSETS].iloc[-253] - 1.0
    vol = RETURNS.loc[:date, RISK_ASSETS].tail(VOLATILITY_WINDOW).std().replace(0, np.nan)
    score = (mom.clip(lower=0) / vol).replace([np.inf, -np.inf], np.nan).fillna(0)
    w = np.zeros(len(TICKERS))
    if score.sum() == 0:
        w[CASH_IDX] = 1.0
    else:
        score /= score.sum()
        for asset, value in score.items():
            w[TICKERS.index(asset)] = value
    return w


def sixty_forty_target() -> np.ndarray:
    """Return the conventional 60 percent SPY and 40 percent IEF target."""
    w = np.zeros(len(TICKERS))
    w[TICKERS.index("SPY")] = 0.60
    w[TICKERS.index("IEF")] = 0.40
    return w


def drawdown_scale(drawdown: float, mode: str,
                   schedule: tuple[tuple[float, float], ...] = DRAWDOWN_SCHEDULE) -> float:
    """Map the strategy's start-of-day drawdown to its active-risk multiplier."""
    if mode == "none":
        return 1.0
    for upper_bound, multiplier in schedule:
        if drawdown < upper_bound:
            return multiplier
    raise RuntimeError("Drawdown schedule must end with an infinite upper bound.")


def validate_configuration() -> None:
    """Fail fast when a documented baseline parameter is changed inconsistently."""
    if not np.isclose(sum(CORE_BUDGETS["TGSB"].values()), 1.0):
        raise ValueError("The TGSB strategic budget must sum to one.")
    probes = {0.00: 1.00, 0.0499: 1.00, 0.05: 0.70,
              0.0999: 0.70, 0.10: 0.40, 0.25: 0.40}
    for drawdown, expected in probes.items():
        actual = drawdown_scale(drawdown, "moderate", DRAWDOWN_SCHEDULE)
        if not np.isclose(actual, expected):
            raise ValueError(
                f"D-TGSB schedule mismatch at drawdown={drawdown:.4f}: "
                f"expected {expected:.2f}, received {actual:.2f}."
            )


def scaled_target(base: np.ndarray, scale: float) -> np.ndarray:
    out = base.copy()
    out[np.arange(len(out)) != CASH_IDX] *= scale
    out[CASH_IDX] += 1.0 - out.sum()
    return out / out.sum()


@dataclass
class State:
    """Track one strategy's weights, after-cost wealth, and realized turnover."""
    name: str
    weights: np.ndarray = field(default_factory=lambda: np.eye(1, len(TICKERS), CASH_IDX).ravel())
    wealth: float = 1.0
    high: float = 1.0
    daily: list[tuple[pd.Timestamp, float]] = field(default_factory=list)
    turnover: list[tuple[pd.Timestamp, float]] = field(default_factory=list)

    def drawdown(self) -> float:
        """Return current positive drawdown from the strategy's own high."""
        return max(0.0, 1.0 - self.wealth / self.high)

    def step(self, date: pd.Timestamp, base_target: np.ndarray, period: pd.DataFrame,
             cost_rate: float, budget_mode: str = "none",
             drawdown_schedule: tuple[tuple[float, float], ...] = DRAWDOWN_SCHEDULE) -> np.ndarray:
        """Trade to a target, apply daily overlay changes, and record net returns."""
        scale = drawdown_scale(self.drawdown(), budget_mode, drawdown_schedule)
        target = scaled_target(base_target, scale)
        initial_turn = 0.5 * float(np.abs(target - self.weights).sum())
        total_turn = initial_turn
        self.weights = target.copy()
        month_returns: list[float] = []
        for k, (day, row) in enumerate(period.iterrows()):
            extra_turn = 0.0
            new_scale = drawdown_scale(self.drawdown(), budget_mode, drawdown_schedule)
            if new_scale != scale:
                desired = scaled_target(base_target, new_scale)
                extra_turn = 0.5 * float(np.abs(desired - self.weights).sum())
                total_turn += extra_turn
                self.weights = desired
                scale = new_scale
            gross = float(self.weights @ row[TICKERS].values)
            cost = cost_rate * (initial_turn if k == 0 else 0.0) + cost_rate * extra_turn
            net = (1.0 - cost) * (1.0 + gross) - 1.0
            self.wealth *= 1.0 + net
            self.high = max(self.high, self.wealth)
            self.daily.append((day, net))
            month_returns.append(net)
            if 1.0 + gross > 0:
                self.weights = self.weights * (1.0 + row[TICKERS].values) / (1.0 + gross)
                self.weights /= self.weights.sum()
        self.turnover.append((date, total_turn))
        return np.asarray(month_returns)


def run_backtest(cost_rate: float = BASE_COST) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run every policy through the common calendar and accounting engine."""
    states = {name: State(name) for name in [
        "TGSB", "D-TGSB", "StaticCore", "TGSB_6M", "PortfolioGate",
        "TGSB_NoSkip", "EqualBudgetMix", "OnlineBudget", "SixtyForty",
        "EqualWeight", "InverseVol", "TSMomentum",
        "GateOnly_SPY", "GateOnly_QQQ", "GateOnly_IEF", "GateOnly_GLD",
        *EXPERTS[1:]
    ]}
    expert_states = {name: State("expert_" + name) for name in EXPERTS}
    pi = np.ones(len(EXPERTS)) / len(EXPERTS)
    pi_rows = []
    eta, anchor = ONLINE_LEARNING_RATE, ONLINE_UNIFORM_ANCHOR
    dates = month_ends()
    for i in range(len(dates) - 1):
        date, nxt = dates[i], dates[i + 1]
        if len(PRICES.loc[:date]) < 258:
            continue
        period = RETURNS[(RETURNS.index > date) & (RETURNS.index <= nxt)]
        if period.empty:
            continue
        expert_targets = np.vstack([trend_target(date, CORE_BUDGETS[n]) for n in EXPERTS])
        target_map = {
            "TGSB": expert_targets[0],
            "D-TGSB": expert_targets[0],
            "StaticCore": trend_target(date, CORE_BUDGETS["TGSB"], gate="none"),
            "TGSB_6M": trend_target(date, CORE_BUDGETS["TGSB"], lookback=126),
            "PortfolioGate": trend_target(date, CORE_BUDGETS["TGSB"], gate="portfolio"),
            "TGSB_NoSkip": trend_target(date, CORE_BUDGETS["TGSB"], skip=0),
            "EqualBudgetMix": expert_targets.mean(axis=0),
            "OnlineBudget": pi @ expert_targets,
            "SixtyForty": sixty_forty_target(),
            "EqualWeight": equal_weight_target(),
            "InverseVol": inverse_vol_target(date),
            "TSMomentum": tsmom_target(date),
            **{
                f"GateOnly_{asset}": trend_target(
                    date, CORE_BUDGETS["TGSB"], gated_assets={asset}
                )
                for asset in CORE_BUDGETS["TGSB"]
            },
            **{n: expert_targets[j] for j, n in enumerate(EXPERTS[1:], start=1)},
        }
        for name, target in target_map.items():
            mode = "moderate" if name == "D-TGSB" else "none"
            states[name].step(date, target, period, cost_rate, mode)

        utilities = []
        for j, name in enumerate(EXPERTS):
            mr = expert_states[name].step(date, expert_targets[j], period, cost_rate)
            utilities.append(math.log(max(1e-9, float(np.prod(1.0 + mr)))))
        u = np.asarray(utilities)
        z = (u - u.mean()) / (u.std() + 1e-12)
        pi = pi * np.exp(eta * z)
        pi /= pi.sum()
        pi = (1.0 - anchor) * pi + anchor / len(EXPERTS)
        pi /= pi.sum()
        pi_rows.append((date, *pi))

    daily = pd.DataFrame({
        name: pd.Series(dict(state.daily)).sort_index() for name, state in states.items()
    }).dropna(how="all").fillna(0.0)
    turnover = pd.DataFrame({
        name: pd.Series(dict(state.turnover)).sort_index() for name, state in states.items()
    }).fillna(0.0)
    probs = pd.DataFrame(pi_rows, columns=["Date", *EXPERTS]).set_index("Date")
    return daily, turnover, probs


def metric_row(r: pd.Series, cash: pd.Series, turn: pd.Series) -> dict[str, float]:
    """Calculate the paper's return, risk, turnover, and wealth statistics."""
    wealth = (1.0 + r).cumprod()
    ann = wealth.iloc[-1] ** (TD / len(r)) - 1.0
    vol = r.std(ddof=1) * math.sqrt(TD)
    excess = r - cash.reindex(r.index).fillna(0)
    sharpe = excess.mean() / r.std(ddof=1) * math.sqrt(TD)
    downside = r[r < 0].std(ddof=1) * math.sqrt(TD)
    sortino = excess.mean() * TD / downside
    dd = wealth / wealth.cummax() - 1.0
    cvar = -r[r <= r.quantile(0.05)].mean()
    return {
        "AnnReturn": ann, "AnnVol": vol, "Sharpe": sharpe, "Sortino": sortino,
        "MaxDD": dd.min(), "Calmar": ann / abs(dd.min()), "CVaR95": cvar,
        "AvgTurnover": turn.mean(), "CumTurnover": turn.sum(),
        "TotalCost": turn.sum() * BASE_COST,
        "TerminalWealth": wealth.iloc[-1],
    }


def performance(daily: pd.DataFrame, turnover: pd.DataFrame) -> pd.DataFrame:
    """Calculate and order full-sample statistics for all strategies."""
    cash = RETURNS[CASH].reindex(daily.index).fillna(0)
    out = pd.DataFrame({n: metric_row(daily[n], cash, turnover[n]) for n in daily}).T
    out.index.name = "Strategy"
    order = ["TGSB", "D-TGSB", "StaticCore", "SixtyForty", "EqualBudgetMix",
             "OnlineBudget", "TGSB_6M", "TGSB_NoSkip", "PortfolioGate",
             "EqualWeight", "InverseVol", "TSMomentum", "GateOnly_SPY",
             "GateOnly_QQQ", "GateOnly_IEF", "GateOnly_GLD", "BudgetBalanced",
             "BudgetGold40", "BudgetBroadEq"]
    return out.reindex([n for n in order if n in out.index])


def gate_panel() -> pd.DataFrame:
    """Return the four asset-level gate states used at each valid decision date."""
    rows = []
    dates = month_ends()
    assets = list(CORE_BUDGETS["TGSB"])
    for i in range(len(dates) - 1):
        date, nxt = dates[i], dates[i + 1]
        hist = PRICES.loc[:date]
        period = RETURNS[(RETURNS.index > date) & (RETURNS.index <= nxt)]
        if len(hist) < 258 or period.empty:
            continue
        momentum = hist.iloc[-1 - TREND_SKIP] / hist.iloc[-1 - TREND_LOOKBACK] - 1.0
        rows.append({"Date": date, **{asset: int(momentum[asset] > 0) for asset in assets}})
    return pd.DataFrame(rows).set_index("Date")


def gate_summary(panel: pd.DataFrame) -> pd.DataFrame:
    """Summarize how often each gate is active, switches, and agrees with peers."""
    rows = []
    for asset in panel:
        peers = [other for other in panel if other != asset]
        agreement = np.mean([(panel[asset] == panel[other]).mean() for other in peers])
        rows.append({
            "Asset": asset,
            "ActiveShare": panel[asset].mean(),
            "InactiveShare": 1.0 - panel[asset].mean(),
            "Switches": int(panel[asset].diff().abs().fillna(0).sum()),
            "MeanPeerAgreement": agreement,
        })
    return pd.DataFrame(rows).set_index("Asset")


def gate_count_distribution(panel: pd.DataFrame) -> pd.DataFrame:
    """Report the share of decisions with zero through four active gates."""
    counts = panel.sum(axis=1).value_counts(normalize=True).reindex(range(5), fill_value=0.0)
    return pd.DataFrame({"DecisionShare": counts}).rename_axis("ActiveGates")


def gate_attribution_2022(daily: pd.DataFrame) -> pd.DataFrame:
    """Compare full and single-asset gate counterfactuals during calendar 2022."""
    names = ["StaticCore", "GateOnly_SPY", "GateOnly_QQQ", "GateOnly_IEF",
             "GateOnly_GLD", "TGSB"]
    rows = []
    static_return = None
    static_maxdd = None
    raw = []
    for name in names:
        r = daily.loc["2022-01-01":"2022-12-31", name]
        wealth = (1.0 + r).cumprod()
        total_return = wealth.iloc[-1] - 1.0
        maxdd = (wealth / wealth.cummax() - 1.0).min()
        raw.append((name, total_return, maxdd))
        if name == "StaticCore":
            static_return, static_maxdd = total_return, maxdd
    assert static_return is not None and static_maxdd is not None
    label_map = {
        "StaticCore": "Static core", "GateOnly_SPY": "Only SPY gated",
        "GateOnly_QQQ": "Only QQQ gated", "GateOnly_IEF": "Only IEF gated",
        "GateOnly_GLD": "Only GLD gated", "TGSB": "All four gated",
    }
    for name, total_return, maxdd in raw:
        rows.append({
            "Policy": label_map[name], "Return": total_return, "MaxDD": maxdd,
            "ReturnDiffVsStatic": total_return - static_return,
            "MaxDDImprovementVsStatic": maxdd - static_maxdd,
        })
    return pd.DataFrame(rows).set_index("Policy")


def drawdown_sensitivity() -> pd.DataFrame:
    """Evaluate threshold and multiplier perturbations around the D-TGSB policy."""
    dates = month_ends()
    rows = []
    for label, schedule in DRAWDOWN_SENSITIVITY_SCHEDULES.items():
        state = State(label)
        for i in range(len(dates) - 1):
            date, nxt = dates[i], dates[i + 1]
            if len(PRICES.loc[:date]) < 258:
                continue
            period = RETURNS[(RETURNS.index > date) & (RETURNS.index <= nxt)]
            if period.empty:
                continue
            target = trend_target(date, CORE_BUDGETS["TGSB"])
            state.step(date, target, period, BASE_COST, "moderate", schedule)
        r = pd.Series(dict(state.daily)).sort_index()
        t = pd.Series(dict(state.turnover)).sort_index()
        cash = RETURNS[CASH].reindex(r.index).fillna(0.0)
        metrics = metric_row(r, cash, t)
        rows.append({"Specification": label, **{
            key: metrics[key] for key in
            ["AnnReturn", "AnnVol", "Sharpe", "MaxDD", "Calmar", "AvgTurnover"]
        }})
    return pd.DataFrame(rows).set_index("Specification")


def expert_similarity(daily: pd.DataFrame, probs: pd.DataFrame) -> pd.DataFrame:
    """Quantify monthly return similarity and the online learner's probability movement."""
    experts = ["TGSB", *EXPERTS[1:]]
    monthly = (1.0 + daily[experts]).resample("ME").prod() - 1.0
    corr = monthly.corr()
    upper = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack()
    return pd.DataFrame([{
        "MeanPairwiseCorrelation": upper.mean(),
        "MinimumPairwiseCorrelation": upper.min(),
        "MaximumPairwiseCorrelation": upper.max(),
        "MeanMaxProbability": probs.max(axis=1).mean(),
        "MaximumProbability": probs.max(axis=1).max(),
        "MeanAbsoluteDeviationFromQuarter": (probs - 0.25).abs().to_numpy().mean(),
    }])


def subperiods(daily: pd.DataFrame, turnover: pd.DataFrame) -> pd.DataFrame:
    """Calculate the prespecified descriptive subperiod comparisons."""
    spans = {
        "2011-2017": (None, "2017-12-31"),
        "2018-2021": ("2018-01-01", "2021-12-31"),
        "2022-2025": ("2022-01-01", None),
    }
    strategies = ["TGSB", "D-TGSB", "SixtyForty", "StaticCore", "OnlineBudget"]
    rows = []
    for label, (start, end) in spans.items():
        sample = daily.loc[start:end]
        cash = RETURNS[CASH].reindex(sample.index).fillna(0)
        for name in strategies:
            row = metric_row(sample[name], cash, turnover[name])
            rows.append({"Period": label, "Strategy": name, **{k: row[k] for k in ["AnnReturn", "AnnVol", "Sharpe", "MaxDD", "Calmar"]}})
    return pd.DataFrame(rows).set_index(["Period", "Strategy"])


def block_bootstrap(daily: pd.DataFrame, reps: int = BOOTSTRAP_REPLICATIONS,
                    block: int = BOOTSTRAP_BLOCK_LENGTH,
                    seed: int = 20260705) -> pd.DataFrame:
    """Form paired moving-block intervals for return and Sharpe differences."""
    rng = np.random.default_rng(seed)
    cash = RETURNS[CASH].reindex(daily.index).fillna(0).values
    comparisons = [
        ("TGSB", "SixtyForty"), ("TGSB", "StaticCore"), ("TGSB", "OnlineBudget"),
        ("D-TGSB", "SixtyForty"), ("D-TGSB", "StaticCore"),
    ]
    n = len(daily)
    starts = np.arange(n - block + 1)

    def stats(x: np.ndarray, rf: np.ndarray) -> tuple[float, float, float]:
        ann = float(np.prod(1.0 + x) ** (TD / len(x)) - 1.0)
        sr = float(np.mean(x - rf) / np.std(x, ddof=1) * math.sqrt(TD))
        wealth = np.cumprod(1.0 + x)
        dd = float(np.min(wealth / np.maximum.accumulate(wealth) - 1.0))
        return ann, sr, dd

    rows = []
    for left, right in comparisons:
        a, b = daily[left].values, daily[right].values
        obs_a, obs_b = stats(a, cash), stats(b, cash)
        observed = np.asarray(obs_a) - np.asarray(obs_b)
        boot = np.empty((reps, 3))
        for rep in range(reps):
            idx: list[int] = []
            while len(idx) < n:
                s = int(rng.choice(starts))
                idx.extend(range(s, s + block))
            ix = np.asarray(idx[:n])
            boot[rep] = np.asarray(stats(a[ix], cash[ix])) - np.asarray(stats(b[ix], cash[ix]))
        rows.append({
            "Comparison": f"{left} - {right}",
            "ReturnDiff": observed[0], "ReturnCI_L": np.quantile(boot[:, 0], .025), "ReturnCI_U": np.quantile(boot[:, 0], .975),
            "SharpeDiff": observed[1], "SharpeCI_L": np.quantile(boot[:, 1], .025), "SharpeCI_U": np.quantile(boot[:, 1], .975),
            "MaxDDDiff": observed[2], "MaxDDCI_L": np.quantile(boot[:, 2], .025), "MaxDDCI_U": np.quantile(boot[:, 2], .975),
        })
    return pd.DataFrame(rows).set_index("Comparison")


def stationary_drawdown_bootstrap(
    daily: pd.DataFrame,
    reps: int = BOOTSTRAP_REPLICATIONS,
    mean_block: int = BOOTSTRAP_BLOCK_LENGTH,
    seed: int = 20260706,
) -> pd.DataFrame:
    """Paired stationary-bootstrap intervals for maximum-drawdown differences.

    Blocks have geometrically distributed lengths and wrap circularly through
    the paired daily-return panel.  The same sampled indices are used for both
    strategies in every comparison.
    """
    rng = np.random.default_rng(seed)
    comparisons = [
        ("TGSB", "SixtyForty"), ("TGSB", "StaticCore"),
        ("TGSB", "OnlineBudget"), ("D-TGSB", "SixtyForty"),
        ("D-TGSB", "StaticCore"),
    ]
    n = len(daily)
    restart_probability = 1.0 / mean_block

    def max_drawdown(x: np.ndarray) -> float:
        wealth = np.cumprod(1.0 + x)
        return float(np.min(wealth / np.maximum.accumulate(wealth) - 1.0))

    rows = []
    for left, right in comparisons:
        a, b = daily[left].to_numpy(), daily[right].to_numpy()
        observed = max_drawdown(a) - max_drawdown(b)
        boot = np.empty(reps)
        for rep in range(reps):
            indices = np.empty(n, dtype=int)
            indices[0] = rng.integers(n)
            for j in range(1, n):
                if rng.random() < restart_probability:
                    indices[j] = rng.integers(n)
                else:
                    indices[j] = (indices[j - 1] + 1) % n
            boot[rep] = max_drawdown(a[indices]) - max_drawdown(b[indices])
        rows.append({
            "Comparison": f"{left} - {right}",
            "MaxDDDiff": observed,
            "MaxDDCI_L": np.quantile(boot, .025),
            "MaxDDCI_U": np.quantile(boot, .975),
        })
    return pd.DataFrame(rows).set_index("Comparison")


def online_fixed_paired_test(daily: pd.DataFrame) -> pd.DataFrame:
    """Paired t-test of monthly OnlineBudget and EqualBudgetMix returns."""
    monthly = (1.0 + daily[["OnlineBudget", "EqualBudgetMix"]]).resample("ME").prod() - 1.0
    difference = monthly["OnlineBudget"] - monthly["EqualBudgetMix"]
    test = scipy_stats.ttest_rel(
        monthly["OnlineBudget"], monthly["EqualBudgetMix"], nan_policy="omit"
    )
    return pd.DataFrame([{
        "Months": int(difference.notna().sum()),
        "MeanMonthlyDiff": float(difference.mean()),
        "TStatistic": float(test.statistic),
        "PValue": float(test.pvalue),
    }])


def mechanism_contrasts(perf: pd.DataFrame) -> pd.DataFrame:
    """Organize the prespecified comparisons around the three research questions."""
    comparisons = [
        ("Independent gating vs static core", "TGSB", "StaticCore"),
        ("Independent gating vs portfolio gate", "TGSB", "PortfolioGate"),
        ("Twelve-month vs six-month gate", "TGSB", "TGSB_6M"),
        ("Skipped-month vs no-skip gate", "TGSB", "TGSB_NoSkip"),
        ("Drawdown overlay vs TGSB", "D-TGSB", "TGSB"),
        ("Online vs fixed averaging", "OnlineBudget", "EqualBudgetMix"),
    ]
    rows = []
    for label, left, right in comparisons:
        rows.append({
            "Contrast": label,
            "ReturnDiff": perf.loc[left, "AnnReturn"] - perf.loc[right, "AnnReturn"],
            "VolDiff": perf.loc[left, "AnnVol"] - perf.loc[right, "AnnVol"],
            "SharpeDiff": perf.loc[left, "Sharpe"] - perf.loc[right, "Sharpe"],
            "MaxDDImprovement": perf.loc[left, "MaxDD"] - perf.loc[right, "MaxDD"],
            "TurnoverDiff": perf.loc[left, "AvgTurnover"] - perf.loc[right, "AvgTurnover"],
        })
    return pd.DataFrame(rows).set_index("Contrast")


def event_diagnostics(daily: pd.DataFrame) -> pd.DataFrame:
    """Summarize each principal strategy inside five disclosed stress windows."""
    events = {
        "2011 downgrade": ("2011-07-22", "2011-10-03"),
        "2018Q4 selloff": ("2018-10-01", "2018-12-31"),
        "COVID crash": ("2020-02-19", "2020-03-31"),
        "2022 inflation": ("2022-01-03", "2022-10-14"),
        "2023 bank stress": ("2023-03-08", "2023-05-08"),
    }
    rows = []
    for event, (start, end) in events.items():
        for name in ["TGSB", "D-TGSB", "SixtyForty", "StaticCore", "OnlineBudget"]:
            r = daily.loc[start:end, name]
            wealth = (1.0 + r).cumprod()
            dd = wealth / wealth.cummax() - 1.0
            rows.append({"Event": event, "Strategy": name, "Return": wealth.iloc[-1] - 1.0,
                         "AnnVol": r.std() * math.sqrt(TD), "MaxDD": dd.min(),
                         "CVaR95": -r[r <= r.quantile(.05)].mean()})
    return pd.DataFrame(rows).set_index(["Event", "Strategy"])


def cost_sensitivity() -> pd.DataFrame:
    """Re-run the common engine over the zero-to-50-basis-point cost grid."""
    rows = []
    for bps in [0, 5, 10, 25, 50]:
        daily, turnover, _ = run_backtest(bps / 10000)
        perf = performance(daily, turnover)
        for name in ["TGSB", "D-TGSB", "SixtyForty", "OnlineBudget"]:
            rows.append({"CostBps": bps, "Strategy": name,
                         **{k: perf.loc[name, k] for k in ["AnnReturn", "Sharpe", "MaxDD", "Calmar"]}})
    return pd.DataFrame(rows).set_index(["CostBps", "Strategy"])


def parameter_multiverse(cost_rate: float = BASE_COST) -> pd.DataFrame:
    """Evaluate the 27 neighboring equity, bond, and gold budgets."""
    rows = []
    dates = month_ends()
    for equity in [0.40, 0.50, 0.60]:
        for q_share in [0.0, 0.2, 0.4]:
            for bonds in [0.20, 0.30, 0.40]:
                gold = 1.0 - equity - bonds
                if gold < -1e-12:
                    continue
                budget = {"SPY": equity * (1 - q_share), "QQQ": equity * q_share, "IEF": bonds, "GLD": gold}
                state = State("candidate")
                for i in range(len(dates) - 1):
                    date, nxt = dates[i], dates[i + 1]
                    if len(PRICES.loc[:date]) < 258:
                        continue
                    period = RETURNS[(RETURNS.index > date) & (RETURNS.index <= nxt)]
                    state.step(date, trend_target(date, budget), period, cost_rate)
                r = pd.Series(dict(state.daily)).sort_index()
                t = pd.Series(dict(state.turnover)).sort_index()
                cash = RETURNS[CASH].reindex(r.index).fillna(0)
                m = metric_row(r, cash, t)
                rows.append({"Equity": equity, "QQQShare": q_share, "Bonds": bonds, "Gold": gold,
                             **{k: m[k] for k in ["AnnReturn", "AnnVol", "Sharpe", "MaxDD", "Calmar"]}})
    return pd.DataFrame(rows).set_index(["Equity", "QQQShare", "Bonds", "Gold"])


def latex_table(df: pd.DataFrame, path: Path, digits: int = 3) -> None:
    """Write a deterministic booktabs table consumed directly by the paper.

    Machine-readable CSV files retain decimal units.  Percentage quantities
    are multiplied by 100 only for the LaTeX display tables and marked with a
    percent sign in the corresponding column header.
    """
    x = df.reset_index()
    header_map = {"AnnReturn": "Return", "AnnVol": "Volatility", "AvgTurnover": "Turnover",
                  "TerminalWealth": "Wealth", "CVaR95": "CVaR95",
                  "ActiveShare": "Active", "InactiveShare": "Inactive",
                  "MeanPeerAgreement": "PeerAgree",
                  "ReturnDiffVsStatic": "ReturnGain",
                  "MaxDDImprovementVsStatic": "MaxDDGain",
                  "Return (95pct CI)": r"Return (95\% CI)",
                  "Sharpe (95pct CI)": r"Sharpe (95\% CI)",
                  "MaxDD (95pct CI)": r"MaxDD (95\% CI)"}
    percentage_columns = {
        "AnnReturn", "AnnVol", "MaxDD", "CVaR95", "AvgTurnover", "TotalCost",
        "ActiveShare", "InactiveShare", "MeanPeerAgreement", "ReturnDiffVsStatic",
        "MaxDDImprovementVsStatic", "ReturnDiff", "VolDiff", "MaxDDImprovement",
        "TurnoverDiff", "Return", "Volatility",
    }
    value_map = {"SixtyForty": "60/40", "StaticCore": "Static core",
                 "EqualBudgetMix": "Fixed budget mix", "OnlineBudget": "Online budget",
                 "EqualWeight": "Equal weight", "InverseVol": "Inverse volatility",
                 "TSMomentum": "Time-series momentum"}
    headers = []
    for column in x.columns:
        header = header_map.get(str(column), str(column)).replace("_", r"\_")
        if str(column) in percentage_columns:
            header += r" (\%)"
        headers.append(header)
    lines = ["\\begin{tabular}{" + "l" * len(x.columns) + "}", "\\toprule",
             " & ".join(headers) + " \\\\", "\\midrule"]
    for _, row in x.iterrows():
        cells = []
        for column, value in row.items():
            if isinstance(value, (float, np.floating)):
                if str(column) in percentage_columns:
                    value *= 100.0
                cells.append(f"{value:.{digits}f}")
            else:
                cells.append(value_map.get(str(value), str(value)).replace("_", r"\_"))
        lines.append(" & ".join(cells) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    validate_configuration()
    print("Validated D-TGSB schedule: <5%=1.00, 5%-<10%=0.70, >=10%=0.40")
    ensure_dirs()
    daily, turnover, probs = run_backtest()
    perf = performance(daily, turnover)
    gates = gate_panel()
    gate_stats = gate_summary(gates)
    gate_counts = gate_count_distribution(gates)
    gate_2022 = gate_attribution_2022(daily)
    dd_sensitivity = drawdown_sensitivity()
    expert_stats = expert_similarity(daily, probs)
    sub = subperiods(daily, turnover)
    boot = block_bootstrap(daily)
    stationary_dd = stationary_drawdown_bootstrap(daily)
    paired_online = online_fixed_paired_test(daily)
    contrasts = mechanism_contrasts(perf)
    events = event_diagnostics(daily)
    costs = cost_sensitivity()
    multi = parameter_multiverse()
    main_perf = perf.loc[
        ["TGSB", "D-TGSB", "StaticCore", "SixtyForty", "EqualBudgetMix",
         "OnlineBudget", "EqualWeight", "InverseVol", "TSMomentum"],
        ["AnnReturn", "AnnVol", "Sharpe", "MaxDD", "Calmar", "CVaR95",
         "AvgTurnover", "TotalCost", "TerminalWealth"],
    ]
    multi_summary = pd.DataFrame({
        "P10": multi.quantile(.10),
        "Median": multi.median(),
        "P90": multi.quantile(.90),
        "TGSB": perf.loc["TGSB", ["AnnReturn", "AnnVol", "Sharpe", "MaxDD", "Calmar"]],
    }).T
    multi_summary.index.name = "Portfolio"
    # Return and Sharpe intervals use fixed 21-day moving blocks.  Maximum
    # drawdown intervals use the stationary bootstrap because drawdown depends
    # on the ordering and persistence of the return path.
    boot_display = pd.DataFrame(index=boot.index)
    boot_display["Return (95pct CI)"] = [
        f"{100*r.ReturnDiff:.3f} [{100*r.ReturnCI_L:.3f}, {100*r.ReturnCI_U:.3f}]"
        for _, r in boot.iterrows()
    ]
    boot_display["Sharpe (95pct CI)"] = [
        f"{r.SharpeDiff:.3f} [{r.SharpeCI_L:.3f}, {r.SharpeCI_U:.3f}]" for _, r in boot.iterrows()
    ]
    boot_display["MaxDD (95pct CI)"] = [
        f"{100*r.MaxDDDiff:.3f} [{100*r.MaxDDCI_L:.3f}, {100*r.MaxDDCI_U:.3f}]"
        for _, r in stationary_dd.reindex(boot.index).iterrows()
    ]
    boot_display.index = (boot_display.index.str.replace("SixtyForty", "60/40", regex=False)
                          .str.replace("StaticCore", "Static core", regex=False)
                          .str.replace("OnlineBudget", "Online budget", regex=False))
    preferred = ["TGSB - Static core", "TGSB - 60/40", "TGSB - Online budget",
                 "D-TGSB - Static core", "D-TGSB - 60/40"]
    boot_display = boot_display.reindex([x for x in preferred if x in boot_display.index])

    daily.to_csv(RESULTS / "daily_returns.csv", float_format="%.10f")
    turnover.to_csv(RESULTS / "turnover.csv", float_format="%.10f")
    probs.to_csv(RESULTS / "online_probabilities.csv", float_format="%.10f")
    gates.to_csv(RESULTS / "gate_states.csv")
    for name, frame in [("performance", perf), ("performance_main", main_perf),
                        ("gate_summary", gate_stats),
                        ("gate_count_distribution", gate_counts),
                        ("gate_attribution_2022", gate_2022),
                        ("drawdown_sensitivity", dd_sensitivity),
                        ("expert_similarity", expert_stats),
                        ("subperiods", sub), ("bootstrap", boot),
                        ("stationary_drawdown", stationary_dd),
                        ("online_fixed_paired_test", paired_online),
                        ("mechanism_contrasts", contrasts),
                        ("bootstrap_display", boot_display), ("events", events),
                        ("costs", costs), ("multiverse", multi),
                        ("multiverse_summary", multi_summary)]:
        frame.to_csv(TABLES / f"{name}.csv", float_format="%.6f")
        latex_table(frame, TABLES / f"{name}.tex")

    selected = FIGURE_STRATEGIES
    wealth = (1.0 + daily[selected]).cumprod()
    wealth.resample("ME").last().rename_axis("Date").to_csv(FIGURES / "monthly_wealth.csv", float_format="%.8f")
    dd = wealth / wealth.cummax() - 1.0
    dd.resample("ME").last().rename_axis("Date").to_csv(FIGURES / "monthly_drawdowns.csv", float_format="%.8f")

    print("\nPERFORMANCE\n", perf.round(4).to_string())
    print("\nSUBPERIODS\n", sub.round(4).to_string())
    print("\nBOOTSTRAP\n", boot.round(4).to_string())
    print("\nMULTIVERSE SUMMARY\n", multi.describe().round(4).to_string())


if __name__ == "__main__":
    main()
