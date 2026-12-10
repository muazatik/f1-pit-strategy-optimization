"""Load the Ergast-schema F1 CSVs and estimate per-race tyre-degradation / pit-loss parameters.

Lap time model for driver d on race lap n with tyre age a (laps since last stop, 1-based):
    t = c_d + phi * n + d1 * a + d2 * a^2 ,  phi<0 (fuel burn-off), d1,d2 >= 0
Fitted per race with driver fixed effects by bounded least squares (a convex QP).
"""
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data_raw"


def load():
    r = pd.read_csv(RAW / "races.csv", na_values="\\N")
    lt = pd.read_csv(RAW / "lap_times.csv", na_values="\\N")
    ps = pd.read_csv(RAW / "pit_stops.csv", na_values="\\N")
    sc = pd.read_csv(RAW / "safety_cars.csv", na_values="\\N")
    vsc = pd.read_csv(RAW / "virtual_safety_cars.csv", na_values="\\N")
    res = pd.read_csv(RAW / "results.csv", na_values="\\N")
    return r, lt, ps, sc, vsc, res


def neutral_laps(r, sc, vsc):
    """dict raceId -> set of laps under SC/VSC (deployment lap .. retreat lap inclusive, +1 restart lap)."""
    key = {f"{y} {n}": i for i, y, n in zip(r.raceId, r.year, r.name)}
    out = {}
    for df in (sc, vsc):
        for _, row in df.iterrows():
            rid = key.get(row.Race)
            if rid is None:
                continue
            end = row.Retreated if pd.notna(row.Retreated) else row.Deployed + row.FullLaps
            out.setdefault(rid, set()).update(range(int(row.Deployed), int(end) + 2))
    return out


def stint_table(lt, ps):
    """Add tyre age to lap table. Returns lap table with columns age, is_in, is_out."""
    lt = lt.sort_values(["raceId", "driverId", "lap"]).copy()
    p = ps[["raceId", "driverId", "lap"]].copy()
    p["pit"] = 1
    lt = lt.merge(p, on=["raceId", "driverId", "lap"], how="left")
    lt["pit"] = lt["pit"].fillna(0)
    g = lt.groupby(["raceId", "driverId"])
    # stint index increments after an in-lap
    lt["stint"] = g["pit"].cumsum() - lt["pit"]
    lt["age"] = lt.groupby(["raceId", "driverId", "stint"]).cumcount() + 1
    lt["is_in"] = lt["pit"] == 1
    lt["is_out"] = lt.groupby(["raceId", "driverId"])["pit"].shift(1).fillna(0) == 1
    return lt


def fit_race(lt_race, neutral):
    """Fit lap-time model on one race. Returns dict or None."""
    d = lt_race.copy()
    d["sec"] = d["milliseconds"] / 1000.0
    clean = d[(d.lap > 1) & ~d.is_in & ~d.is_out & ~d.lap.isin(neutral)]
    ref = clean["sec"].quantile(0.10)
    clean = clean[clean["sec"] < 1.07 * ref]
    if len(clean) < 300:
        return None
    # wet-race detector: clean laps spread widely
    if clean["sec"].median() > 1.10 * ref:
        return None
    # driver fixed effects by demeaning
    X = np.c_[clean["lap"], clean["age"], clean["age"] ** 2].astype(float)
    y = clean["sec"].values.astype(float)
    grp = clean["driverId"].values
    dfm = pd.DataFrame(np.c_[X, y])
    dm = dfm - dfm.groupby(grp).transform("mean")
    Xd, yd = dm.iloc[:, :3].values, dm.iloc[:, 3].values
    lb = [-0.12, 0.0, 0.0]
    ub = [-0.005, 0.30, 0.01]
    sol = lsq_linear(Xd, yd, bounds=(lb, ub))
    phi, d1, d2 = sol.x
    resid = yd - Xd @ sol.x
    fe = pd.Series(y - X @ sol.x).groupby(grp).mean()
    return dict(phi=phi, d1=d1, d2=d2, rmse=float(np.sqrt(np.mean(resid**2))), n_obs=len(clean),
                fe=fe.to_dict())


def pit_losses(lt_race, par, neutral):
    """Pit loss (s) = (in-lap + out-lap time) - 2 x field-median time of non-pitting cars on the same laps
    (relative metric, valid also under SC/VSC). Returns (green list, neutral list)."""
    d = lt_race.copy()
    d["sec"] = d["milliseconds"] / 1000.0
    field = d[~d.is_in & ~d.is_out].groupby("lap")["sec"].median()
    green, sc = [], []
    for drv, g in d.groupby("driverId"):
        g = g.set_index("lap")
        for lap in g.index[g.is_in]:
            if lap + 1 not in g.index or lap < 3 or lap not in field.index or lap + 1 not in field.index:
                continue
            loss = g.loc[lap, "sec"] + g.loc[lap + 1, "sec"] - field[lap] - field[lap + 1]
            if not (5 < loss < 45):
                continue
            neutral_stop = (lap in neutral) or (lap + 1 in neutral)
            (sc if neutral_stop else green).append(loss)
    return green, sc


def stint_lengths(lt_race):
    return lt_race.groupby(["driverId", "stint"]).size()


def build_parameter_table(years=(2022, 2023, 2024)):
    r, lt, ps, sc, vsc, res = load()
    neutral = neutral_laps(r, sc, vsc)
    lt = lt.merge(r[["raceId", "year"]], on="raceId")
    lt = lt[lt.year.isin(years)]
    lt = stint_table(lt, ps)
    rows, sc_all, gr_all = [], [], []
    for rid, g in lt.groupby("raceId"):
        nl = neutral.get(rid, set())
        par = fit_race(g, nl)
        if par is None:
            continue
        gl, sl = pit_losses(g, par, nl)
        if len(gl) < 5:
            continue
        sl_ = stint_lengths(g)
        N = int(g.lap.max())
        P = float(np.median(gl))
        if sl:
            sc_all.extend(sl); gr_all.extend(gl)
        rows.append(dict(raceId=rid, year=int(r.loc[r.raceId == rid, "year"].iloc[0]),
                         name=r.loc[r.raceId == rid, "name"].iloc[0], N=N, phi=par["phi"], d1=par["d1"],
                         d2=par["d2"], rmse=par["rmse"], pit_loss=P, n_pits=len(gl),
                         lmax=int(sl_.quantile(0.98)), lmax_obs=int(sl_.max())))
    tab = pd.DataFrame(rows)
    tab = tab[tab.pit_loss < 30].reset_index(drop=True)
    rho = float(np.median(sc_all) / np.median(gr_all)) if len(sc_all) > 10 else 0.6
    n_sc_stops = len(sc_all)
    # SC process statistics 2018-2024
    rr = r[(r.year >= 2018) & (r.year <= 2024)]
    key = {f"{y} {n}": i for i, y, n in zip(r.raceId, r.year, r.name)}
    s2 = sc.copy()
    s2["rid"] = s2.Race.map(key)
    s2 = s2[s2.rid.isin(rr.raceId)]
    n_lap_total = lt_laps_total(r, years=range(2018, 2025))
    p_start = len(s2) / n_lap_total
    mean_dur = float((s2.Retreated.fillna(s2.Deployed + s2.FullLaps) - s2.Deployed + 1).mean())
    return tab, dict(rho=rho, n_sc_stops=n_sc_stops, p_start=p_start, mean_dur=mean_dur, n_sc=len(s2)), ps, lt, r, res


def lt_laps_total(r, years):
    lt = pd.read_csv(RAW / "lap_times.csv", na_values="\\N", usecols=["raceId", "lap"])
    m = lt.groupby("raceId").lap.max()
    ids = r[r.year.isin(list(years))].raceId
    return float(m.reindex(ids).dropna().sum())


if __name__ == "__main__":
    tab, sc, *_ = build_parameter_table()
    pd.set_option("display.width", 200)
    print(tab.round(3).to_string())
    print(sc)
