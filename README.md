# Trend Gating, Drawdown Budgets, and the Limits of Online Adaptation in Multi-Asset Allocation

This repository contains the research proposal, the adjusted-price panel, and the baseline empirical implementation for a rule-based multi-asset ETF allocation study. The code applies the same timing, transaction-cost, and weight-drift conventions to the proposed policies and comparator portfolios.

## Repository structure

- `Gp No. 16016_M4_Research_Proposal v8.tex` - LaTeX source.
- `code/config.py` - model, data, and output configuration.
- `code/preliminary_study.py` - baseline backtest and output generation.
- `data/adjusted_prices.csv` - daily adjusted closing prices.
- `results/preliminary_performance.csv` - preliminary performance measures.
- `results/preliminary_performance_table.tex` - table included by the proposal.
- `results/daily_strategy_returns.csv` - after-cost daily strategy returns.
- `results/monthly_turnover.csv` - one-way turnover by decision period.
- `results/monthly_wealth.csv` and `results/monthly_drawdowns.csv` - monthly path data.
- `results/wealth_paths.pdf` and `results/drawdown_paths.pdf` - figures included by the proposal.
- `requirements.txt` - Python dependencies.
- `CONTRIBUTORS.md` - project contributors.

## Python environment

Python 3.10 or later is recommended.

```bash
pip install -r requirements.txt
```

## Reproduce the preliminary results

Run the following command from the repository root:

```bash
python code/preliminary_study.py
```

The script writes the baseline files listed above. The proposal reads the generated LaTeX table and PDF figures directly from the `results/` directory.

## Repository

Private repository: https://github.com/lleonajw/Gp-16016-Capstone-Project-202606

## Compile the proposal

A TeX distribution with `latexmk` and the standard mathematics and graphics packages is required.

```bash
latexmk -pdf -interaction=nonstopmode "Gp No. 16016_M4_Research_Proposal v8.tex"
```

The empirical workflow is designed to be extended without changing the baseline accounting engine. Stress-window analysis, temporal stability, transaction-cost sensitivity, mechanism ablations, neighboring-budget analysis, and paired moving-block bootstrap inference can be added as separate analysis modules.
