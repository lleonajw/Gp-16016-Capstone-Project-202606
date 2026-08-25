# Group 16016 Capstone Research Project

This repository reproduces the paper **Trend Gating, Drawdown Budgets, and the Limits of Online Adaptation in Multi-Asset Allocation**.

Public repository: <https://github.com/lleonajw/Gp-16016-Capstone-Project-202606>

The one-page Solution Design Document is included as `Solution Design Document.pdf`; its LaTeX source is `solution_design.tex`. Both files are located in the repository root beside this README.

## Repository structure

- `code/config.py` contains the disclosed baseline parameters, strategic budgets, drawdown schedules, and file paths.
- `code/run_study.py` is the single empirical entry point. It runs all policies through the same calendar and accounting engine and regenerates the reported outputs.
- `code/validate_outputs.py` checks the headline report values and the links among daily returns, tables, and figure data.
- `data/adjusted_prices.csv` is the common adjusted-price panel used by every strategy.
- `results/tables/` contains machine-readable CSV files and corresponding LaTeX display tables.
- `results/figures/` contains the monthly wealth and drawdown series plotted in the report.
- `main.tex` and `works_cited.tex` contain the report and MLA Works Cited entries.
- `Solution Design Document.pdf` and `solution_design.tex` are the one-page Solution Design Document and its LaTeX source. Both are stored in the repository root.
- `CONTRIBUTORS.md` records group membership and author order.

## Requirements

- Python 3.10 or later
- Packages listed in `requirements.txt`
- A LaTeX distribution with `latexmk` only if the report must be recompiled

The analysis is deterministic under the disclosed random seeds. Runtime depends on the computer because the paired bootstrap procedures perform repeated path calculations.

## Reproduce the analysis

From the repository root:

```bash
python -m pip install -r requirements.txt
python code/run_study.py
python code/validate_outputs.py
```

`code/run_study.py` reads the baseline parameters from `code/config.py`, reads `data/adjusted_prices.csv`, and regenerates the CSV and LaTeX tables under `results/tables/`, together with monthly figure data under `results/figures/`.

A successful check ends with:

```text
Checks complete: tables, figures, and reported values agree.
```

## Critical code components

- `trend_target()` forms asset-level or portfolio-level trend gates using only prices available at the decision date. Inactive strategic budgets are assigned to BIL rather than redistributed to other risky assets.
- `drawdown_scale()` maps the portfolio's start-of-day drawdown to the disclosed D-TGSB active-risk multiplier.
- `State.trade()` applies target changes, daily weight drift, proportional transaction costs, and after-cost wealth accounting for one strategy.
- `run_backtest()` places every policy on the same decision calendar and uses the same data, execution timing, and cost convention.
- `gate_attribution_2022()` keeps three sleeves active and gates one sleeve at a time to identify the historical channel of the 2022 result.
- `block_bootstrap()` forms paired moving-block intervals for annual-return and Sharpe differences.
- `stationary_drawdown_bootstrap()` forms paired stationary-bootstrap intervals for maximum-drawdown differences, preserving the order dependence of drawdown.
- `drawdown_sensitivity()`, `cost_sensitivity()`, and `parameter_multiverse()` run the disclosed robustness exercises.
- `validate_outputs.py` asserts the principal report values and verifies that monthly wealth and drawdown files are exact transformations of the submitted daily return panel.

## Information timing and reproducibility controls

- Signals are formed at observed month ends and implemented on the next trading day.
- The principal trend signal compares prices 21 and 252 trading days before the decision date.
- Online probabilities are updated only after a holding month is complete and affect the next target.
- All strategies share one adjusted-price panel, decision calendar, daily weight-drift process, and transaction-cost convention.
- Baseline parameters and bootstrap settings are centralized in `code/config.py`.
- CSV files retain decimal units for machine readability; LaTeX display tables show percentage quantities with percent signs.

## Paper-to-output map

- The principal-assets and research-design tables are maintained directly in `main.tex`.
- The full-sample performance table uses `results/tables/performance_main.tex`.
- The mechanism-contrast table uses `results/tables/mechanism_contrasts.tex`.
- Gate-state and 2022 attribution tables use `gate_summary.tex` and `gate_attribution_2022.tex`.
- The D-TGSB calibration table uses `drawdown_sensitivity.tex`.
- Figures 1 and 2 use `results/figures/monthly_wealth.csv` and `monthly_drawdowns.csv`.
- Inference, event, cost, and budget tables use correspondingly named files in `results/tables/`.

The report's rounded principal values are assertions in the checking script. A successful run confirms the numerical links among the daily return panel, generated tables, plotted monthly series, and principal claims.

## Output locations

- Full daily strategy returns: `results/daily_returns.csv`
- Daily turnover: `results/turnover.csv`
- Gate states: `results/gate_states.csv`
- Online probabilities: `results/online_probabilities.csv`
- Report tables: `results/tables/`
- Figure series: `results/figures/`

## Compile the report

```bash
latexmk -pdf -interaction=nonstopmode main.tex
```

The project uses WQU LaTeX Template 3 (`elsarticle`) with embedded Latin Modern vector fonts.

## Compile the Solution Design Document

```bash
latexmk -pdf -interaction=nonstopmode solution_design.tex
```

The Solution Design Document and its LaTeX source are included in the repository root so that the document can be reviewed and reproduced directly.

## Troubleshooting

- Run commands from the repository root so relative paths resolve correctly.
- If an import fails, reinstall packages with `python -m pip install -r requirements.txt`.
- If the checks report a mismatch, rerun `python code/run_study.py` before running the checks again, and do not edit generated CSV or LaTeX tables manually.
- The repository includes the adjusted-price data required for reproduction; no external data download is needed during execution.
