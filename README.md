# F1 Pit-Stop Strategy Optimization

Term project for Optimization Theory. The question: on which laps should a Formula 1 car change tyres?

The problem is modelled from real race data and solved with methods that match its structure:

| Part | Problem class | Method |
|---|---|---|
| Tyre degradation and pit-loss estimation | Convex QP (bounded least squares) | SciPy `lsq_linear` |
| Deterministic stop planning | Integer program / shortest path on a DAG | Dynamic programming (exact), MILP with HiGHS, genetic algorithm |
| Safety-car uncertainty | Finite-horizon MDP | Backward induction |

## Main results (60 dry races, 2022-2024)

- DP and MILP return the same optimum on every race (max difference 1e-10 s); DP is about 30x faster.
- The GA finds the optimum in 98.9% of runs but gives no optimality guarantee.
- The adaptive safety-car policy saves 0.21 s per race on average over the best fixed plan, and up to 1.6 s when safety cars are 16x more frequent.
- The model prefers fewer stops than race winners actually made (1.3 vs 2.0). Tyre compounds are not in the data, so this is a limit of the model and not a claim about team performance. See the paper's limitations section.

## Project layout

```
src/data.py        data loading, lap-time model fit, pit-loss and safety-car statistics
src/opt.py         DP, MILP, GA, safety-car-aware plan, MDP, Monte Carlo evaluation
run_all.py         runs all experiments, writes results/ and figures/
results/           CSV/JSON outputs used in the paper
figures/           paper figures and the graphical abstract
paper/main.tex     IEEE-format paper (IEEEtran)
```

## Getting started

Requires Python 3.10+.

```
pip install -r requirements.txt
```

### Data

The project uses the Ergast-schema Formula 1 tables (`lap_times`, `pit_stops`, `races`, `results`, `safety_cars`, `virtual_safety_cars`). These are the same tables as the Kaggle "Formula 1 World Championship" dataset. Kaggle downloads need an account, so the project uses an open CC0 copy of the data:

```
mkdir data_raw
curl -L -o data_raw/data.zip https://github.com/TracingInsights/RaceData/releases/latest/download/data.zip
python -m zipfile -e data_raw/data.zip data_raw
```

If you already have the Kaggle files, copy the CSVs into `data_raw/` instead.

### Run

```
python run_all.py
```

This takes about one minute on a normal desktop CPU. It writes the per-race table, summary statistics and sensitivity results to `results/` and all figures to `figures/`. The random seed is fixed (42).

## Paper

`paper/main.tex` uses the `IEEEtran` class. Compile it with `pdflatex` (or on Overleaf) with the `figures/` folder next to it.

## Limitations

- No tyre-compound data, so one pooled degradation curve is used per race.
- One car is optimized in isolation: no traffic, undercut or opponent reactions.
- Safety-car occurrence is modelled as homogeneous over time and the same for all tracks.
- Parameters are fitted and evaluated on the same races; wet races are excluded.
