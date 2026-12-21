import itertools, math, numpy as np, dimod, neal
from scipy.optimize import milp, LinearConstraint, Bounds
SA = neal.SimulatedAnnealingSampler()

def gen(rng, J, M, tight=1.1):
    w = rng.integers(2, 10, size=J)
    cost = rng.integers(1, 31, size=(J, M))
    cap = np.full(M, int(math.ceil(w.sum() * tight / M)))
    return dict(w=w, cost=cost, cap=cap, J=J, M=M)

def opt(I):
    J, M, w, cost, cap = I['J'], I['M'], I['w'], I['cost'], I['cap']
    n = J*M; c = cost.reshape(-1).astype(float)
    A1 = np.zeros((J, n)); A2 = np.zeros((M, n))
    for j in range(J):
        for m in range(M): A1[j, j*M+m] = 1; A2[m, j*M+m] = w[j]
    r = milp(c, constraints=[LinearConstraint(A1, 1, 1), LinearConstraint(A2, -np.inf, cap)],
             integrality=np.ones(n), bounds=Bounds(0, 1))
    return r.fun

V = lambda j, m: f'y{j}_{m}'

def decode(I, s):
    J, M, w, cost, cap = I['J'], I['M'], I['w'], I['cost'], I['cap']
    load = np.zeros(M); tot = 0
    for j in range(J):
        ms = [m for m in range(M) if s.get(V(j, m), 0) == 1]
        if len(ms) != 1: return None
        load[ms[0]] += w[j]; tot += cost[j, ms[0]]
    return tot if (load <= cap).all() else None

def coef_range(bqm):
    c = np.abs(np.array(list(bqm.linear.values()) + list(bqm.quadratic.values()))); c = c[c > 1e-9]
    return float(c.max()/c.min())

def evaluate(compiler, insts, opts, reads=100, sweeps=1000, seed0=0):
    rows = []
    for k, (I, o) in enumerate(zip(insts, opts)):
        bqm = compiler(I)
        ss = SA.sample(bqm, num_reads=reads, num_sweeps=sweeps, seed=seed0+k)
        vals = [decode(I, dict(s)) for s in ss.samples()]
        f = [v for v in vals if v is not None]
        best = 100*(min(f)-o)/o if f else None
        rows.append(dict(nvars=bqm.num_variables, nquad=bqm.num_interactions, rng=coef_range(bqm),
                         feas=len(f)/reads, best=best))
    feas = np.mean([r['feas'] for r in rows])
    return dict(nvars=np.mean([r['nvars'] for r in rows]), nquad=np.mean([r['nquad'] for r in rows]),
                rng=float(np.median([r['rng'] for r in rows])), feas=100*feas,
                gap=float(np.mean([r['best'] if r['best'] is not None else 50 for r in rows])),
                nopt=sum(1 for r in rows if r['best'] is not None and r['best'] < 1e-6),
                nofeas=sum(1 for r in rows if r['best'] is None),
                score=float(np.mean([r['best'] if r['best'] is not None else 50 for r in rows]) + 10*(1-feas)))

# ---- building blocks ----
def onehot(bqm, I, A):  # A: scalar or per-job array
    J, M = I['J'], I['M']; A = np.broadcast_to(np.asarray(A, float), (J,))
    for j in range(J):
        for m in range(M): bqm.add_linear(V(j, m), -A[j])
        for m, k in itertools.combinations(range(M), 2): bqm.add_quadratic(V(j, m), V(j, k), 2*A[j])
        bqm.offset += A[j]

def objective(bqm, I, shift=False):
    c = I['cost'].astype(float)
    if shift: c = c - c.min(axis=1, keepdims=True)
    for j in range(I['J']):
        for m in range(I['M']): bqm.add_linear(V(j, m), c[j, m])

def cap_slack(bqm, I, m, lam):
    C = int(I['cap'][m]); terms = [(V(j, m), float(I['w'][j])) for j in range(I['J'])]
    nb = math.ceil(math.log2(C+1)); ww = [2**b for b in range(nb)]; ww[-1] = C - sum(ww[:-1])
    terms += [(f's{m}_{b}', float(ww[b])) for b in range(nb)]
    for u, a in terms: bqm.add_linear(u, lam*(a*a - 2*C*a))
    for (u, a), (v, b) in itertools.combinations(terms, 2): bqm.add_quadratic(u, v, 2*lam*a*b)
    bqm.offset += lam*C*C

def cap_unbal(bqm, I, m, l1, l2):
    C = int(I['cap'][m]); terms = [(V(j, m), float(I['w'][j])) for j in range(I['J'])]
    for u, a in terms: bqm.add_linear(u, l1*a + l2*(a*a - 2*C*a))
    for (u, a), (v, b) in itertools.combinations(terms, 2): bqm.add_quadratic(u, v, 2*l2*a*b)
    bqm.offset += -l1*C + l2*C*C

def new(): return dimod.BinaryQuadraticModel('BINARY')
