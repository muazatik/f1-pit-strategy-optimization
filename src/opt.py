"""Pit-stop strategy optimisation: DP, MILP (shortest-path flow), GA, SC-aware open-loop DP and MDP."""
import time
import numpy as np


class Race:
    """Race instance. Cost = total tyre-degradation time + pit-loss time (fuel & base pace are strategy-independent)."""

    def __init__(self, N, d1, d2, pit_loss, lmax, rho=0.83, p_start=0.013, mean_dur=5.2):
        self.N, self.d1, self.d2, self.P = int(N), d1, d2, pit_loss
        self.lmax = max(int(lmax), int(np.ceil(N / 2)))  # feasibility of a 1-stop plan
        self.rho, self.p, self.q = rho, p_start, 1.0 / mean_dur
        a = np.arange(0, self.N + 2, dtype=float)
        self.cum = np.cumsum(d1 * a + d2 * a ** 2)  # cum[L] = sum_{a=1..L} deg(a)

    def stint(self, L):
        return self.cum[L]

    def sc_marginal(self):
        """P(SC active on lap n), n=1..N, from the 2-state Markov chain."""
        pi = np.zeros(self.N + 1)
        for n in range(1, self.N):
            pi[n + 1] = pi[n] * (1 - self.q) + (1 - pi[n]) * self.p
        return pi

    def plan_cost(self, pits, pit_costs=None):
        """pits: sorted lap numbers after which we stop. Green-flag cost unless pit_costs array (index=lap) given."""
        b = [0] + list(pits) + [self.N]
        c = 0.0
        for i in range(len(b) - 1):
            L = b[i + 1] - b[i]
            if L > self.lmax:
                return np.inf
            c += self.stint(L)
        for n in pits:
            c += self.P if pit_costs is None else pit_costs[n]
        return c if len(pits) >= 1 else np.inf


# ---------------------------------------------------------------- exact DP (deterministic / open-loop)
def dp_plan(race, pit_costs=None):
    """Shortest path on DAG of stop laps. pit_costs[n] = cost of stopping after lap n (default green P)."""
    N = race.N
    pc = np.full(N + 1, race.P) if pit_costs is None else pit_costs
    INF = np.inf
    V = np.full((N + 1, 2), INF)  # V[j][s]: best cost at stop-lap j; s=0 no stop yet, 1 at least one
    arg = {}
    for j in range(1, N + 1):
        for i in range(max(0, j - race.lmax), j):
            L = j - i
            if i == 0:
                c = race.stint(L)
                if c < V[j][0]:
                    V[j][0], arg[(j, 0)] = c, (0, 0)
            else:
                for s in (0, 1):
                    if np.isfinite(V[i][s]):
                        c = V[i][s] + pc[i] + race.stint(L)
                        if c < V[j][1]:
                            V[j][1], arg[(j, 1)] = c, (i, s)
    j, s, pits = N, 1, []
    if not np.isfinite(V[N][1]):
        return None, np.inf
    while True:
        i, s2 = arg[(j, s)]
        if i == 0:
            break
        pits.append(i)
        j, s = i, s2
    return sorted(pits), V[N][1]


# ---------------------------------------------------------------- MILP: shortest-path flow formulation
def milp_plan(race, pit_costs=None):
    """Binary arc variables x_ij (stint from lap i+1..j); flow conservation; >=1 stop. Solved with HiGHS."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import lil_matrix
    N = race.N
    pc = np.full(N + 1, race.P) if pit_costs is None else pit_costs
    arcs = [(i, j) for i in range(N) for j in range(i + 1, min(N, i + race.lmax) + 1) if not (i == 0 and j == N)]
    c = np.array([race.stint(j - i) + (pc[i] if i > 0 else 0.0) for i, j in arcs])
    A = lil_matrix((N + 1, len(arcs)))
    for k, (i, j) in enumerate(arcs):
        A[i, k] += 1
        A[j, k] -= 1
    rhs = np.zeros(N + 1)
    rhs[0], rhs[N] = 1, -1
    res = milp(c, constraints=LinearConstraint(A.tocsr(), rhs, rhs), integrality=np.ones(len(arcs)),
               bounds=Bounds(0, 1))
    if res.x is None:
        return None, np.inf
    pits = sorted(j for k, (i, j) in enumerate(arcs) if res.x[k] > 0.5 and j != N)
    return pits, float(res.fun)


# ---------------------------------------------------------------- GA baseline
def ga_plan(race, seed=0, pop=60, gens=150, pit_costs=None):
    rng = np.random.default_rng(seed)
    N = race.N
    pc = None if pit_costs is None else pit_costs

    def rand_ind():
        k = rng.integers(1, 4)
        return sorted(rng.choice(np.arange(1, N), size=k, replace=False).tolist())

    def fit(ind):
        return race.plan_cost(ind, pc)

    P = [rand_ind() for _ in range(pop)]
    for _ in range(gens):
        f = np.array([fit(i) for i in P])
        order = np.argsort(f)
        P = [P[i] for i in order]
        new = P[:6]
        while len(new) < pop:
            a, b = rng.choice(20, 2, replace=False)
            pa, pb = P[a], P[b]
            child = sorted(set(pa[: len(pa) // 2 + 1] + pb[len(pb) // 2:]))
            child = [int(c) for c in child]
            if rng.random() < 0.6 and child:
                k = rng.integers(len(child))
                child[k] = int(np.clip(child[k] + rng.integers(-4, 5), 1, N - 1))
            if rng.random() < 0.1:
                child = child + [int(rng.integers(1, N))]
            if rng.random() < 0.1 and len(child) > 1:
                child.pop(int(rng.integers(len(child))))
            child = sorted(set(child))
            if child:
                new.append(child)
        P = new
    f = np.array([fit(i) for i in P])
    k = int(np.argmin(f))
    return P[k], float(f[k])


# ---------------------------------------------------------------- SC-aware open loop plan
def sc_open_loop_plan(race):
    pi = race.sc_marginal()
    pc = race.P * (1 - pi * (1 - race.rho))
    return dp_plan(race, pc)


# ---------------------------------------------------------------- MDP (closed loop)
def mdp_policy(race):
    """Backward induction. State (n, age a, stopped s, sc c). Returns policy array pol[n,a,s,c] in {0,1}
    (1 = pit at end of lap n) and value V[1,1,0,0]."""
    N, M = race.N, race.lmax
    deg = np.array([race.d1 * a + race.d2 * a * a for a in range(M + 2)])
    p, q = race.p, race.q
    # transition P(c'|c)
    T = np.array([[1 - p, p], [q, 1 - q]])
    INF = 1e9
    V = np.full((N + 2, M + 2, 2, 2), INF)
    pol = np.zeros((N + 1, M + 2, 2, 2), dtype=np.int8)
    for a in range(1, M + 1):
        for s in (0, 1):
            for c in (0, 1):
                V[N, a, s, c] = deg[a] if s == 1 else INF
    for n in range(N - 1, 0, -1):
        for a in range(1, M + 1):
            for s in (0, 1):
                for c in (0, 1):
                    ec = lambda aa, ss: sum(T[c, c2] * V[n + 1, aa, ss, c2] for c2 in (0, 1))
                    stay = deg[a] + (ec(a + 1, s) if a + 1 <= M else INF)
                    pit = deg[a] + race.P * (race.rho if c else 1.0) + ec(1, 1)
                    if pit < stay:
                        V[n, a, s, c], pol[n, a, s, c] = pit, 1
                    else:
                        V[n, a, s, c] = stay
    return pol, V[1, 1, 0, 0]


# ---------------------------------------------------------------- Monte-Carlo evaluation
def sample_sc(race, n_sims, rng):
    c = np.zeros((n_sims, race.N + 1), dtype=np.int8)  # c[:,n] SC active on lap n
    for n in range(1, race.N):
        u = rng.random(n_sims)
        c[:, n + 1] = np.where(c[:, n] == 1, (u > race.q), (u < race.p)).astype(np.int8)
    return c


def eval_open_loop(race, pits, sc):
    base = race.plan_cost(pits, np.zeros(race.N + 1))  # tyre part only
    pit_cost = np.zeros(sc.shape[0])
    for n in pits:
        pit_cost += race.P * np.where(sc[:, n] == 1, race.rho, 1.0)
    return base + pit_cost


def eval_policy(race, pol, sc):
    S = sc.shape[0]
    a = np.ones(S, dtype=int)
    s = np.zeros(S, dtype=int)
    cost = np.zeros(S)
    for n in range(1, race.N + 1):
        cost += race.d1 * a + race.d2 * a ** 2
        if n == race.N:
            break
        act = pol[n, np.minimum(a, race.lmax), s, sc[:, n]] == 1
        cost += act * race.P * np.where(sc[:, n] == 1, race.rho, 1.0)
        a = np.where(act, 1, a + 1)
        s = np.where(act, 1, s)
    assert (a <= race.lmax + 1).all()
    return cost


def timed(fn, *a, **k):
    t = time.perf_counter()
    out = fn(*a, **k)
    return out, time.perf_counter() - t
