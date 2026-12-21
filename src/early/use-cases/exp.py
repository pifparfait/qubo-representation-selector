import itertools, math, json, time
import numpy as np, dimod, neal

SA = neal.SimulatedAnnealingSampler()
READS, SWEEPS = 200, 1000

def coef_range(bqm):
    c = np.abs(np.array(list(bqm.linear.values()) + list(bqm.quadratic.values())))
    c = c[c > 1e-9]
    return float(c.max() / c.min())

def stats(bqm):
    return dict(nvars=bqm.num_variables, nquad=bqm.num_interactions, rng=coef_range(bqm))

def run(bqm, decode, opt, seed, reads=READS):
    ss = SA.sample(bqm, num_reads=reads, num_sweeps=SWEEPS, seed=seed)
    gaps = []
    for s in ss.samples():
        v = decode(dict(s))
        if v is not None:
            gaps.append(100 * (v - opt) / abs(opt))
    feas = len(gaps) / reads
    best = min(gaps) if gaps else None
    return feas, best

# ---------------- Max-Cut ----------------
def maxcut_inst(n, p, rng):
    E = [(i, j) for i in range(n) for j in range(i+1, n) if rng.random() < p]
    return n, E
def maxcut_opt(n, E):
    X = ((np.arange(2**n)[:, None] >> np.arange(n)) & 1).astype(np.int8)
    cut = np.zeros(2**n, dtype=np.int32)
    for i, j in E: cut += (X[:, i] != X[:, j])
    return -int(cut.max())  # minimise -cut
def maxcut_bqm(inst, variant):
    n, E = inst
    bqm = dimod.BinaryQuadraticModel('BINARY')
    for i, j in E:
        bqm.add_linear(i, -1); bqm.add_linear(j, -1); bqm.add_quadratic(i, j, 2)
    if variant['fix0']:
        bqm.fix_variable(0, 0)
    def dec(s):
        x = {**s, **({0: 0} if variant['fix0'] else {})}
        return -sum(x[i] != x[j] for i, j in E)
    return bqm, dec

# ---------------- TSP ----------------
def tsp_inst(n, rng):
    P = rng.random((n, 2)); D = np.linalg.norm(P[:, None] - P[None], axis=2); return D
def tsp_opt(D):
    n = len(D); best = math.inf
    for perm in itertools.permutations(range(1, n)):
        t = [0, *perm]; L = sum(D[t[k], t[(k+1) % n]] for k in range(n)); best = min(best, L)
    return best
def tsp_bqm(D, variant):
    n = len(D); A = variant['A'] * D.max()
    fix = variant['fix0']
    cities = range(1, n) if fix else range(n)
    pos = range(1, n) if fix else range(n)
    v = lambda c, p: f'x{c}_{p}'
    bqm = dimod.BinaryQuadraticModel('BINARY')
    for c in cities:  # each city once
        for p in pos: bqm.add_linear(v(c, p), -A)
        for p, q in itertools.combinations(pos, 2): bqm.add_quadratic(v(c, p), v(c, q), 2*A)
    for p in pos:     # each position once
        for c, d in itertools.combinations(cities, 2): bqm.add_quadratic(v(c, p), v(d, p), 2*A)
    # distance
    def term(c, p, d, q, w):
        if fix and (c == 0 or d == 0):
            if c == 0 and p == 0: bqm.add_linear(v(d, q), w)
            elif d == 0 and q == 0: bqm.add_linear(v(c, p), w)
        else:
            bqm.add_quadratic(v(c, p), v(d, q), w)
    for p in range(n):
        q = (p + 1) % n
        for c in range(n):
            for d in range(n):
                if c == d: continue
                if fix and ((c == 0) != (p == 0) or (d == 0) != (q == 0)): continue
                term(c, p, d, q, D[c, d])
    def dec(s):
        tour = [None]*n
        if fix: tour[0] = 0
        for c in cities:
            ps = [p for p in pos if s[v(c, p)] == 1]
            if len(ps) != 1: return None
            if tour[ps[0]] is not None: return None
            tour[ps[0]] = c
        if None in tour: return None
        return sum(D[tour[k], tour[(k+1) % n]] for k in range(n))
    return bqm, dec

# ---------------- Portfolio (cardinality <= K) ----------------
def port_inst(n, rng):
    mu = rng.uniform(0.02, 0.15, n)
    F = rng.normal(size=(n, 3)); S = F @ F.T * 0.01 + np.diag(rng.uniform(0.005, 0.03, n))
    return mu, S
K_PORT, Q_RISK = 5, 2.0
def port_obj_all(mu, S):
    n = len(mu); best = math.inf
    for k in range(1, K_PORT+1):
        for c in itertools.combinations(range(n), k):
            c = list(c); val = Q_RISK*S[np.ix_(c, c)].sum() - mu[c].sum(); best = min(best, val)
    return best
def port_bqm(inst, variant):
    mu, S = inst; n = len(mu); K = K_PORT
    bqm = dimod.BinaryQuadraticModel('BINARY')
    for i in range(n): bqm.add_linear(i, -mu[i] + Q_RISK*S[i, i])
    for i, j in itertools.combinations(range(n), 2): bqm.add_quadratic(i, j, 2*Q_RISK*S[i, j])
    scale = mu.max()
    # h = K - sum x >= 0
    if variant['enc'] == 'slack':
        lam = variant['lam'] * scale
        nb = math.ceil(math.log2(K + 1)); w = [2**b for b in range(nb)]; w[-1] = K - sum(w[:-1])
        terms = [(i, 1.0) for i in range(n)] + [(f's{b}', float(w[b])) for b in range(nb)]
        bqm.update(dimod.BinaryQuadraticModel.from_qubo({}))
        # lam*(sum a_i x_i - K)^2
        for (u, a) in terms: bqm.add_linear(u, lam*(a*a - 2*K*a))
        for (u, a), (vv, b) in itertools.combinations(terms, 2): bqm.add_quadratic(u, vv, 2*lam*a*b)
        bqm.offset += lam*K*K
    else:  # unbalanced: -l1*h + l2*h^2
        l1, l2 = variant['l1']*scale, variant['l2']*scale
        # h = K - sum x ; h^2 = K^2 - 2K sum x + sum x_i + 2 sum_{i<j} x_i x_j
        for i in range(n): bqm.add_linear(i, l1 + l2*(1 - 2*K))
        for i, j in itertools.combinations(range(n), 2): bqm.add_quadratic(i, j, 2*l2)
        bqm.offset += -l1*K + l2*K*K
    def dec(s):
        x = np.array([s[i] for i in range(n)])
        if x.sum() > K or x.sum() == 0: return None
        c = np.where(x)[0]; return Q_RISK*S[np.ix_(c, c)].sum() - mu[c].sum()
    return bqm, dec

# ---------------- GAP scheduling (jobs -> machines with capacity) ----------------
NJ, NM = 8, 3
def gap_inst(rng):
    w = rng.integers(2, 7, size=NJ); cost = rng.integers(1, 20, size=(NJ, NM))
    cap = np.full(NM, int(math.ceil(w.sum() * 1.15 / NM)))
    return w, cost, cap
def gap_opt(inst):
    w, cost, cap = inst; best = math.inf
    for a in itertools.product(range(NM), repeat=NJ):
        load = np.zeros(NM, int)
        for j, m in enumerate(a): load[m] += w[j]
        if (load <= cap).all(): best = min(best, sum(cost[j, m] for j, m in enumerate(a)))
    return best
def gap_bqm(inst, variant):
    w, cost, cap = inst; scale = cost.max()
    A = variant['A'] * scale
    v = lambda j, m: f'y{j}_{m}'
    bqm = dimod.BinaryQuadraticModel('BINARY')
    for j in range(NJ):
        for m in range(NM): bqm.add_linear(v(j, m), float(cost[j, m]) - A)
        for m, k in itertools.combinations(range(NM), 2): bqm.add_quadratic(v(j, m), v(j, k), 2*A)
        bqm.offset += A
    for m in range(NM):
        C = int(cap[m]); terms = [(v(j, m), float(w[j])) for j in range(NJ)]
        if variant['enc'] == 'slack':
            lam = variant['lam'] * scale
            nb = math.ceil(math.log2(C + 1)); ww = [2**b for b in range(nb)]; ww[-1] = C - sum(ww[:-1])
            terms2 = terms + [(f's{m}_{b}', float(ww[b])) for b in range(nb)]
            for (u, a) in terms2: bqm.add_linear(u, lam*(a*a - 2*C*a))
            for (u, a), (vv, b) in itertools.combinations(terms2, 2): bqm.add_quadratic(u, vv, 2*lam*a*b)
            bqm.offset += lam*C*C
        else:
            l1, l2 = variant['l1']*scale, variant['l2']*scale
            # -l1*(C - L) + l2*(C - L)^2, L = sum w x
            for (u, a) in terms: bqm.add_linear(u, l1*a + l2*(a*a - 2*C*a))
            for (u, a), (vv, b) in itertools.combinations(terms, 2): bqm.add_quadratic(u, vv, 2*l2*a*b)
            bqm.offset += -l1*C + l2*C*C
    def dec(s):
        load = np.zeros(NM); tot = 0
        for j in range(NJ):
            ms = [m for m in range(NM) if s[v(j, m)] == 1]
            if len(ms) != 1: return None
            load[ms[0]] += w[j]; tot += cost[j, ms[0]]
        if (load > cap).any(): return None
        return tot
    return bqm, dec

# --------------- agentic-style search: propose variants, score on train ---------------
def score(feas, best):
    return (best if best is not None else 100.0) + 20*(1 - feas)

PROBLEMS = {
 'Max-Cut (n=16)': dict(
    gen=lambda r: maxcut_inst(16, 0.4, r), opt=lambda i: maxcut_opt(*i), build=maxcut_bqm,
    std={'fix0': False}, cands=[{'fix0': False}, {'fix0': True}]),
 'TSP (8 cities)': dict(
    gen=lambda r: tsp_inst(8, r), opt=tsp_opt, build=tsp_bqm,
    std={'fix0': False, 'A': 8.0},
    cands=[{'fix0': f, 'A': a} for f in (False, True) for a in (0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0)]),
 'Portfolio (20 assets, K<=5)': dict(
    gen=lambda r: port_inst(20, r), opt=lambda i: port_obj_all(*i), build=port_bqm,
    std={'enc': 'slack', 'lam': 1.0},
    cands=[{'enc': 'slack', 'lam': l} for l in (0.1, 0.3, 1.0, 3.0)] +
          [{'enc': 'unbal', 'l1': a, 'l2': b} for a in (0.1, 0.3, 1.0) for b in (0.03, 0.1, 0.3, 1.0)]),
 'Scheduling GAP (8 tasks x 3 machines)': dict(
    gen=gap_inst, opt=gap_opt, build=gap_bqm,
    std={'enc': 'slack', 'A': 2.0, 'lam': 1.0},
    cands=[{'enc': 'slack', 'A': A, 'lam': l} for A in (1.0, 2.0) for l in (0.05, 0.2, 1.0)] +
          [{'enc': 'unbal', 'A': A, 'l1': a, 'l2': b} for A in (1.0, 2.0) for a in (0.1, 0.3, 1.0) for b in (0.01, 0.03, 0.1)]),
}

out = {}
for name, P in PROBLEMS.items():
    t0 = time.time()
    rng = np.random.default_rng(7)
    train = [P['gen'](rng) for _ in range(4)]; train_opt = [P['opt'](i) for i in train]
    test = [P['gen'](rng) for _ in range(10)]; test_opt = [P['opt'](i) for i in test]
    # agent loop
    best_c, best_s = None, math.inf
    for c in P['cands']:
        s = 0.01*P['build'](train[0], c)[0].num_variables + np.mean([score(*run(*P['build'](i, c), o, seed=k, reads=60)) for k, (i, o) in enumerate(zip(train, train_opt))])
        if s < best_s: best_c, best_s = c, s
    res = {}
    for label, c in (('standard', P['std']), ('improved', best_c)):
        rows = []
        for k, (i, o) in enumerate(zip(test, test_opt)):
            bqm, dec = P['build'](i, c); st = stats(bqm); f, b = run(bqm, dec, o, seed=100+k)
            rows.append({**st, 'feas': f, 'best': b})
        res[label] = dict(variant=c,
            nvars=np.mean([r['nvars'] for r in rows]), nquad=np.mean([r['nquad'] for r in rows]),
            rng=np.median([r['rng'] for r in rows]), feas=100*np.mean([r['feas'] for r in rows]),
            gap=np.mean([r['best'] if r['best'] is not None else np.nan for r in rows]),
            solved=sum(1 for r in rows if r['best'] is not None and r['best'] < 1e-6),
            nofeas=sum(1 for r in rows if r['best'] is None))
    out[name] = res
    print(name, f'{time.time()-t0:.0f}s', json.dumps(res, default=float))
json.dump(out, open('/home/user/qubo/results.json', 'w'), default=float, indent=1)
