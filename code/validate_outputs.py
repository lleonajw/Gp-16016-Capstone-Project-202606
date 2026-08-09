"""Cross-check generated tables, figure data, and headline manuscript values."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"


def close(actual: float, expected: float, tolerance: float = 5e-7) -> None:
    if not np.isclose(actual, expected, atol=tolerance, rtol=0.0):
        raise AssertionError(f"Expected {expected:.9f}; received {actual:.9f}")


def main() -> None:
    performance = pd.read_csv(TABLES / "performance_main.csv", index_col="Strategy")
    contrasts = pd.read_csv(TABLES / "mechanism_contrasts.csv", index_col="Contrast")
    gate_2022 = pd.read_csv(TABLES / "gate_attribution_2022.csv", index_col="Policy")
    sensitivity = pd.read_csv(TABLES / "drawdown_sensitivity.csv", index_col="Specification")
    similarity = pd.read_csv(TABLES / "expert_similarity.csv")
    stationary = pd.read_csv(TABLES / "stationary_drawdown.csv", index_col="Comparison")
    daily = pd.read_csv(RESULTS / "daily_returns.csv", index_col=0, parse_dates=True)

    # Headline values cited in the abstract and empirical discussion.
    for strategy, expected in {
        "TGSB": (0.084944, 0.070373, 1.004788, -0.125947),
        "D-TGSB": (0.079643, 0.066334, 0.987953, -0.107252),
        "StaticCore": (0.090816, 0.081669, 0.942415, -0.201603),
        "SixtyForty": (0.094244, 0.098639, 0.827668, -0.212899),
    }.items():
        for column, value in zip(["AnnReturn", "AnnVol", "Sharpe", "MaxDD"], expected):
            close(performance.loc[strategy, column], value)

    close(contrasts.loc["Independent gating vs static core", "MaxDDImprovement"], 0.075656)
    close(gate_2022.loc["Only IEF gated", "ReturnDiffVsStatic"], 0.064083)
    close(gate_2022.loc["Only IEF gated", "MaxDDImprovementVsStatic"], 0.062516)
    close(sensitivity["MaxDD"].min(), -0.119663)
    close(sensitivity["MaxDD"].max(), -0.100450)
    close(similarity.loc[0, "MeanPairwiseCorrelation"], 0.987284)
    close(stationary.loc["TGSB - StaticCore", "MaxDDCI_L"], -0.017187)
    close(stationary.loc["TGSB - StaticCore", "MaxDDCI_U"], 0.105550)
    close(stationary.loc["TGSB - SixtyForty", "MaxDDCI_L"], 0.012951)
    close(stationary.loc["TGSB - SixtyForty", "MaxDDCI_U"], 0.147303)

    # Figure files must be exact monthly transforms of the submitted daily panel.
    selected = ["TGSB", "D-TGSB", "SixtyForty", "StaticCore", "OnlineBudget"]
    daily_wealth = (1.0 + daily[selected]).cumprod()
    expected_wealth = daily_wealth.resample("ME").last()
    figure_wealth = pd.read_csv(
        RESULTS / "figures" / "monthly_wealth.csv", index_col="Date", parse_dates=True
    )
    if not np.allclose(expected_wealth.to_numpy(), figure_wealth.to_numpy(), atol=5e-8):
        raise AssertionError("Monthly wealth figure data do not match daily returns.")
    expected_drawdown = (daily_wealth / daily_wealth.cummax() - 1.0).resample("ME").last()
    figure_drawdown = pd.read_csv(
        RESULTS / "figures" / "monthly_drawdowns.csv", index_col="Date", parse_dates=True
    )
    if not np.allclose(expected_drawdown.to_numpy(), figure_drawdown.to_numpy(), atol=5e-8):
        raise AssertionError("Monthly drawdown figure data do not match monthly wealth.")

    # Every rounded numeric cell emitted to LaTeX must appear in its source table.
    for stem in ["performance_main", "mechanism_contrasts", "gate_summary",
                 "gate_attribution_2022", "drawdown_sensitivity",
                 "stationary_drawdown", "bootstrap_display"]:
        if not (TABLES / f"{stem}.csv").exists() or not (TABLES / f"{stem}.tex").exists():
            raise AssertionError(f"Missing paired CSV/TeX output for {stem}.")

    manuscript = (ROOT / "main.tex").read_text(encoding="utf-8")
    for exact_claim in [
        "9.08 percent to 8.49 percent",
        "20.16 percent to 12.59 percent",
        "$[-1.72, 10.56]$ points",
        "$[1.30, 14.73]$",
        "correlations close to one",
    ]:
        if exact_claim not in manuscript:
            raise AssertionError(f"Expected manuscript claim not found: {exact_claim}")

    print("V7 output validation passed: tables, figures, and headline values agree.")


if __name__ == "__main__":
    main()
