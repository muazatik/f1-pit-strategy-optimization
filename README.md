# Optimal Formula 1 pit-stop strategy (Optimization Theory term project)

Convex tyre-degradation fit (bounded LS) -> exact shortest-path DP / MILP / GA for the deterministic stop-planning problem -> safety-car MDP.

## Reproduce
```
pip install -r requirements.txt
# data: Ergast-schema CSVs (Kaggle "Formula 1 World Championship" equivalent, CC0 mirror)
curl -L -o data_raw/data.zip https://github.com/TracingInsights/RaceData/releases/latest/download/data.zip
python -m zipfile -e data_raw/data.zip data_raw
python run_all.py          # ~1 min; writes results/*.csv|json and figures/*
```
Layout: `src/data.py` (loading, parameter fit), `src/opt.py` (DP, MILP, GA, SC open-loop, MDP, Monte Carlo), `run_all.py` (all experiments/figures), `paper/main.tex` (IEEEtran; build on Overleaf or with pdflatex, figures in `figures/`).
Note: the mirror is updated regularly; the paper's numbers use the release downloaded on 2026-11-23 (2022-2024 seasons are final).
