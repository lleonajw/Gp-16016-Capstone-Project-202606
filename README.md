# Group 16016 Capstone Research Project

This package reproduces the paper **Trend Gating, Drawdown Budgets, and the Limits of Online Adaptation in Multi-Asset Allocation**.

Private repository: <https://github.com/lleonajw/Gp-16016-Capstone-Project-202606>

The instructor and authorized peer reviewers should be granted read-only access through the repository settings.

## Repository structure

- `code/config.py` contains the disclosed baseline parameters and paths.
- `code/run_study.py` is the single empirical entry point.
- `data/adjusted_prices.csv` is the common adjusted-price panel.
- `results/tables/` contains the machine-readable and LaTeX tables used in the paper.
- `results/figures/` contains the monthly wealth and drawdown series plotted in the paper.
- `main.tex` and `works_cited.tex` contain the manuscript and MLA Works Cited entries.
- `CONTRIBUTORS.md` records the group membership and author order.

## Reproduce the analysis

From the project root:

```bash
python -m pip install -r requirements.txt
python code/run_study.py
python code/validate_outputs.py
```

`code/run_study.py` reads the baseline parameters from `code/config.py`, reads `data/adjusted_prices.csv`, and regenerates all CSV and LaTeX tables under `results/tables/`, together with the monthly figure data under `results/figures/`.

## Paper-to-output map

- Table 1 (research design) is maintained directly in `main.tex`.
- Table 2 (full-sample performance) uses `results/tables/performance_main.tex`.
- Table 3 (mechanism contrasts) uses `results/tables/mechanism_contrasts.tex`.
- The gate-state and 2022 attribution tables use `gate_summary.tex` and `gate_attribution_2022.tex`.
- The D-TGSB calibration table uses `drawdown_sensitivity.tex`.
- Figures 1 and 2 use `results/figures/monthly_wealth.csv` and `monthly_drawdowns.csv`.
- The inference, event, cost, and budget tables use the correspondingly named files in `results/tables/`.

`code/validate_outputs.py` checks the headline manuscript values and verifies that both figure-data files are exact monthly transformations of the submitted daily return panel.

The manuscript's rounded headline values are assertions in the validation script. A successful run therefore confirms the numerical links among the daily return panel, generated tables, plotted monthly series, and the principal claims in the abstract and results discussion.

## Compile the paper

```bash
latexmk -pdf -interaction=nonstopmode main.tex
```

The project uses WQU LaTeX Template 3 (`elsarticle`) with embedded Latin Modern vector fonts.
