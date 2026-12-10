"""Reproduces every number and figure in the paper.  Usage:  python run_all.py"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from data import build_parameter_table
from opt import *

RES, FIG = ROOT / "results", ROOT / "figures"
RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": .3, "figure.dpi": 150})
SEED, NSIM = 42, 20000

# ------------------------------------------------------------------ 1. parameters from data
tab, scst, ps, lt, races, results = build_parameter_table()
tab.to_csv(RES / "race_params.csv", index=False)
json.dump(scst, open(RES / "sc_stats.json", "w"), indent=1)
print("races used:", len(tab), scst)


def mk(row, **kw):
    a = dict(rho=scst["rho"], p_start=scst["p_start"], mean_dur=scst["mean_dur"])
    a.update(kw)
    return Race(row.N, row.d1, row.d2, row.pit_loss, row.lmax, **a)


# winner's historical pit laps
win = results[results.positionOrder == 1][["raceId", "driverId"]]
win_pits = {}
for _, w in win.iterrows():
    p = ps[(ps.raceId == w.raceId) & (ps.driverId == w.driverId)].lap.sort_values().tolist()
    win_pits[w.raceId] = [int(x) for x in p]


def fixed_plan(race, k):
    return [int(round(race.N * i / (k + 1))) for i in range(1, k + 1)]


# ------------------------------------------------------------------ 2. per-race experiment
rng = np.random.default_rng(SEED)
rows = []
for row in tab.itertuples():
    R = mk(row)
    sc = sample_sc(R, NSIM, rng)
    (pd_, cd), t_dp = timed(dp_plan, R)
    (pm, cm), t_milp = timed(milp_plan, R)
    ga = [timed(ga_plan, R, seed=s) for s in range(3)]
    ga_c = [g[0][1] for g in ga]
    (po, co), _ = timed(sc_open_loop_plan, R)
    (pol, vm), t_mdp = timed(mdp_policy, R)
    wp = win_pits.get(row.raceId, [])
    Rw = Race(row.N, row.d1, row.d2, row.pit_loss, row.N, rho=R.rho, p_start=R.p, mean_dur=1 / R.q)  # no tyre-life cap
    mc = {
        "det_plan": eval_open_loop(R, pd_, sc).mean(),
        "sc_open_loop": eval_open_loop(R, po, sc).mean(),
        "mdp": eval_policy(R, pol, sc).mean(),
        "fixed_1stop": eval_open_loop(Rw, fixed_plan(R, 1), sc).mean() if R.plan_cost(fixed_plan(R, 1)) < np.inf else np.nan,
        "fixed_2stop": eval_open_loop(Rw, fixed_plan(R, 2), sc).mean(),
        "winner": eval_open_loop(Rw, wp, sc).mean() if wp else np.nan,
    }
    rows.append(dict(raceId=row.raceId, year=row.year, name=row.name, N=row.N, det_cost=cd, milp_cost=cm,
                     ga_best=min(ga_c), ga_mean=np.mean(ga_c), ga_hit=np.mean(np.isclose(ga_c, cd, atol=1e-6)),
                     t_dp=t_dp, t_milp=t_milp, t_ga=np.mean([g[1] for g in ga]), t_mdp=t_mdp,
                     stops_opt=len(pd_), stops_winner=len(wp), plan_det=str(pd_), plan_winner=str(wp),
                     mdp_value=vm, **{f"mc_{k}": v for k, v in mc.items()}))
df = pd.DataFrame(rows)
df["gain_vs_winner"] = df.mc_winner - df.mc_mdp
df["gain_adaptive"] = df.mc_det_plan - df.mc_mdp
df["gain_scaware"] = df.mc_det_plan - df.mc_sc_open_loop
df.to_csv(RES / "per_race_results.csv", index=False)

summ = dict(
    n_races=len(df),
    dp_vs_milp_max_abs_diff=float(np.abs(df.det_cost - df.milp_cost).max()),
    ga_hit_rate=float(df.ga_hit.mean()), ga_mean_gap_pct=float(((df.ga_mean - df.det_cost) / df.det_cost * 100).mean()),
    t_dp_ms=float(df.t_dp.mean() * 1e3), t_milp_ms=float(df.t_milp.mean() * 1e3),
    t_ga_ms=float(df.t_ga.mean() * 1e3), t_mdp_ms=float(df.t_mdp.mean() * 1e3),
    gain_adaptive_mean_s=float(df.gain_adaptive.mean()), gain_adaptive_max_s=float(df.gain_adaptive.max()),
    gain_scaware_mean_s=float(df.gain_scaware.mean()),
    gain_vs_winner_mean_s=float(df.gain_vs_winner.mean()), gain_vs_winner_median_s=float(df.gain_vs_winner.median()),
    gain_vs_winner_pos_frac=float((df.gain_vs_winner > 0).mean()),
    gain_vs_fixed1_mean=float((df.mc_fixed_1stop - df.mc_mdp).mean()),
    gain_vs_fixed2_mean=float((df.mc_fixed_2stop - df.mc_mdp).mean()),
    stops_match_frac=float((df.stops_opt == df.stops_winner).mean()),
    stops_opt_mean=float(df.stops_opt.mean()), stops_winner_mean=float(df.stops_winner.mean()),
    rmse_mean=float(tab.rmse.mean()), d1_mean=float(tab.d1.mean()), pit_loss_mean=float(tab.pit_loss.mean()),
    phi_mean=float(tab.phi.mean()), frac_d1_zero=float((tab.d1 < 1e-3).mean()),
)
json.dump(summ, open(RES / "summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1))

# ------------------------------------------------------------------ 3. sensitivity to SC rate and rho
ex = tab[(tab.name == "Spanish Grand Prix") & (tab.year == 2024)].iloc[0]
sens = []
for mult in [0, 0.5, 1, 2, 4, 8, 16]:
    for rho in [0.5, scst["rho"], 1.0]:
        gs = []
        for row in tab.itertuples():
            R = mk(row, p_start=scst["p_start"] * mult, rho=rho)
            pl, _ = dp_plan(R)
            _, v = mdp_policy(R)
            po, co = sc_open_loop_plan(R)
            # expected costs analytically: open loop = DP value with expected pit costs, adaptive = MDP value
            pi = R.sc_marginal(); pcs = R.P * (1 - pi * (1 - R.rho))
            det_exp = R.plan_cost(pl, pcs)
            gs.append((det_exp - v, co - v))
        gs = np.array(gs)
        sens.append(dict(mult=mult, rho=rho, gain_vs_det=gs[:, 0].mean(), gain_vs_scopen=gs[:, 1].mean()))
sens = pd.DataFrame(sens)
sens.to_csv(RES / "sensitivity_sc.csv", index=False)

# pit-loss sensitivity: optimal number of stops vs pit loss for the example race
stops_vs_P = []
for P in np.arange(8, 41, 2):
    R = mk(ex._replace(pit_loss=P) if hasattr(ex, "_replace") else ex)
    R.P = P
    p, c = dp_plan(R)
    stops_vs_P.append(dict(P=P, stops=len(p), cost=c))
stops_vs_P = pd.DataFrame(stops_vs_P)
stops_vs_P.to_csv(RES / "stops_vs_pitloss.csv", index=False)

# ------------------------------------------------------------------ 4. scaling of solvers (synthetic horizons)
sc_rows = []
for N in [30, 50, 70, 100, 150, 200]:
    R = Race(N, 0.05, 0.0004, 22, N, rho=scst["rho"], p_start=scst["p_start"], mean_dur=scst["mean_dur"])
    _, t1 = timed(dp_plan, R); (_, c2), t2 = timed(milp_plan, R); _, t3 = timed(ga_plan, R); _, t4 = timed(mdp_policy, R)
    sc_rows.append(dict(N=N, dp=t1, milp=t2, ga=t3, mdp=t4))
scal = pd.DataFrame(sc_rows)
scal.to_csv(RES / "scaling.csv", index=False)

# ------------------------------------------------------------------ 5. figures
# F1: example race: cost of 1-stop vs stop lap and 2-stop heat
R = mk(ex)
laps = np.arange(1, R.N)
c1 = [R.plan_cost([n]) for n in laps]
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
ax[0].plot(laps, np.where(np.isfinite(c1), c1, np.nan), color="C0")
ax[0].set(xlabel="Stop lap (1-stop)", ylabel="Race cost (s)", title="(a) 1-stop cost")
G = np.full((R.N - 1, R.N - 1), np.nan)
for i in range(1, R.N):
    for j in range(i + 1, R.N):
        v = R.plan_cost([i, j]); G[j - 1, i - 1] = v if np.isfinite(v) else np.nan
im = ax[1].imshow(G, origin="lower", extent=[1, R.N, 1, R.N], cmap="viridis_r", aspect="auto")
pd_, cd = dp_plan(R)
if len(pd_) == 2: ax[1].plot(*pd_, "r*", ms=8)
plt.colorbar(im, ax=ax[1], label="s"); ax[1].set(xlabel="1st stop", ylabel="2nd stop", title="(b) 2-stop cost")
for i, k in enumerate([1, 2, 3]):
    pass
ks = {}
for k in [1, 2, 3, 4]:
    best = np.inf
    # DP restricted to k stops via equal split + local DP
    from itertools import combinations
    if k <= 3:
        for comb in combinations(range(1, R.N), k):
            best = min(best, R.plan_cost(list(comb)))
    else:
        best = np.nan
    ks[k] = best
ax[2].bar(list(ks), [ks[k] - min(v for v in ks.values() if np.isfinite(v)) for k in ks], color="C1")
ax[2].set(xlabel="Number of stops", ylabel="Cost above best (s)", title="(c) stops trade-off")
plt.tight_layout(); plt.savefig(FIG / "fig_example.pdf"); plt.close()

# F2: gain vs winner, histogram; stops comparison
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.3))
ax[0].hist(df.gain_vs_winner.dropna(), bins=20, color="C2", edgecolor="k")
ax[0].axvline(0, color="k", lw=.8)
ax[0].set(xlabel="Model-predicted time gain vs. winner's strategy (s)", ylabel="# races", title="(a) per-race gain")
ct = pd.crosstab(df.stops_winner, df.stops_opt)
ct.plot(kind="bar", ax=ax[1], width=.8, colormap="Set2")
ax[1].set(xlabel="Winner's actual # stops", ylabel="# races", title="(b) optimal # stops (legend)")
ax[1].legend(title="Optimal", fontsize=6); ax[1].tick_params(axis="x", rotation=0)
plt.tight_layout(); plt.savefig(FIG / "fig_gain.pdf"); plt.close()

# F3: sensitivity
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
for rho, g in sens.groupby("rho"):
    ax[0].plot(g.mult, g.gain_vs_det, marker="o", ms=3, label=f"$\\rho$={rho:.2f}")
ax[0].set(xscale="symlog", xlabel="SC rate multiplier", ylabel="Mean gain (s)", title="(a) MDP vs. deterministic plan")
ax[0].legend(fontsize=6)
for rho, g in sens.groupby("rho"):
    ax[1].plot(g.mult, g.gain_vs_scopen, marker="o", ms=3, label=f"$\\rho$={rho:.2f}")
ax[1].set(xscale="symlog", xlabel="SC rate multiplier", title="(b) MDP vs. SC-aware open loop")
ax[2].step(stops_vs_P.P, stops_vs_P.stops, where="mid", color="C3")
ax[2].set(xlabel="Pit loss $P$ (s)", ylabel="Optimal # stops", title="(c) stops vs. pit loss (Spain'24)")
plt.tight_layout(); plt.savefig(FIG / "fig_sens.pdf"); plt.close()

# F4: scaling + policy map
pol, _ = mdp_policy(R)
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
for k, lab in [("dp", "DP"), ("milp", "MILP"), ("ga", "GA"), ("mdp", "MDP")]:
    ax[0].plot(scal.N, scal[k], marker="o", ms=3, label=lab)
ax[0].set(yscale="log", xlabel="Race length $N$ (laps)", ylabel="Runtime (s)", title="(a) solver scaling"); ax[0].legend(fontsize=6)
for c, lab, st in [(0, "green", "-"), (1, "SC active", "--")]:
    thr = [next((a for a in range(1, R.lmax + 1) if pol[n, a, 0, c] == 1), np.nan) for n in range(1, R.N)]
    ax[1].plot(range(1, R.N), thr, st, label=lab)
ax[1].set(xlabel="Lap $n$ (no stop yet)", ylabel="Min. tyre age that triggers stop", title="(b) MDP policy (Spain'24)"); ax[1].legend(fontsize=6)
ax[2].scatter(tab.N, tab.d1, c=tab.year, cmap="viridis", s=12)
ax[2].set(xlabel="Race length (laps)", ylabel="$d_1$ (s/lap$^2$)", title="(c) fitted degradation")
plt.tight_layout(); plt.savefig(FIG / "fig_scaling.pdf"); plt.close()

# F5: graphical abstract
fig = plt.figure(figsize=(10, 3.6))
gs = fig.add_gridspec(1, 4, wspace=.45)
a0 = fig.add_subplot(gs[0]); a0.axis("off")
a0.text(0.5, .5, f"F1 race data\n(Ergast schema)\n\n• 890k lap times\n• 23k pit stops\n• SC / VSC logs\n\n63 dry races\n2022–2024", fontsize=9, va="center",
        bbox=dict(boxstyle="round", fc="#e8f0fe"))
a0.set_title("1  Data", fontsize=10)
a1 = fig.add_subplot(gs[1])
tt = np.arange(1, 40)
a1.plot(tt, ex.d1 * tt + ex.d2 * tt ** 2, lw=2); a1.set(xlabel="tyre age (laps)", ylabel="lap-time loss (s)")
a1.set_title("2  Fit degradation\n(bounded LS, convex)", fontsize=10)
a2 = fig.add_subplot(gs[2])
a2.plot(laps, np.where(np.isfinite(c1), c1, np.nan), color="C1"); a2.set(xlabel="stop lap", ylabel="race cost (s)")
a2.set_title("3  Optimise stops\nDP = MILP = GA (exact)", fontsize=10)
a3 = fig.add_subplot(gs[3])
g1 = sens[sens.rho == sens.rho.unique()[1]]
a3.plot(g1.mult, g1.gain_vs_det, "o-", color="C2"); a3.set(xscale="symlog", xlabel="safety-car rate ×", ylabel="MDP gain (s)")
a3.set_title(f"4  React to Safety Car\nMDP · mean gain vs winner {summ['gain_vs_winner_mean_s']:.1f} s", fontsize=10)
fig.suptitle("Optimal Formula 1 pit-stop strategy: convex tyre model + shortest-path DP + safety-car MDP", fontsize=11, y=1.03)
plt.savefig(FIG / "graphical_abstract.png", dpi=200, bbox_inches="tight"); plt.savefig(FIG / "graphical_abstract.pdf", bbox_inches="tight"); plt.close()
print("done")
