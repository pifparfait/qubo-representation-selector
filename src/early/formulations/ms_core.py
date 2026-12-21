import glob, os, numpy as np, dimod, neal, itertools
from scipy.optimize import milp, LinearConstraint, Bounds
SA = neal.SimulatedAnnealingSampler()
D = 'external/QOBLIB/01-marketsplit/instances'
def load(path):
    t = ' '.join(l for l in open(path) if not l.lstrip().startswith('#')).split(); m, n = int(t[0]), int(t[1]); v = np.array(t[2:], dtype=np.int64).reshape(m, n+1)
    return dict(A=v[:, :n], b=v[:, n], m=m, n=n, name=os.path.basename(path))
def family(m): return [load(p) for p in sorted(glob.glob(f'{D}/ms_{m:02d}_*.dat'))]
def feasible(I, tl=20):
    A, b = I['A'], I['b']
    r = milp(np.zeros(I['n']), constraints=[LinearConstraint(A, b, b)], integrality=np.ones(I['n']), bounds=Bounds(0, 1), options={'time_limit': tl})
    return {0: True, 2: False}.get(r.status, None)
def residual(I, x): return int(np.abs(I['A'] @ x - I['b']).sum())
def coef_range(bqm):
    c = np.abs(np.array(list(bqm.linear.values()) + list(bqm.quadratic.values()))); c = c[c > 1e-9]; return float(c.max()/c.min())
def quad_from_rows(rows, rhs, n, w=None):
    # sum_k w_k (rows_k x - rhs_k)^2 as BQM
    w = np.ones(len(rows)) if w is None else np.asarray(w, float)
    R = np.asarray(rows, float); r = np.asarray(rhs, float)
    Q = (R.T * w) @ R; lin = np.diag(Q) - 2 * (R.T * w) @ r
    bqm = dimod.BinaryQuadraticModel('BINARY')
    for i in range(n): bqm.add_linear(i, lin[i])
    for i in range(n):
        for j in range(i+1, n):
            if abs(Q[i, j]) > 1e-12: bqm.add_quadratic(i, j, 2*Q[i, j])
    bqm.offset += float((w * r * r).sum()); return bqm
def evaluate(compiler, insts, reads=200, sweeps=2000, seed0=0):
    rows = []
    for k, I in enumerate(insts):
        bqm = compiler(I); ss = SA.sample(bqm, num_reads=reads, num_sweeps=sweeps, seed=seed0+k)
        X = ss.record.sample[:, np.argsort(ss.variables)] if True else None
        order = list(ss.variables); X = np.array([[s[i] for i in range(I['n'])] for s in ss.samples()])
        res = np.abs(X @ I['A'].T - I['b']).sum(1)
        rows.append(dict(hit=float((res == 0).mean()), best=int(res.min()), med=float(np.median(res)), rng=coef_range(bqm)))
    return dict(solved=sum(r['best'] == 0 for r in rows), hit=100*np.mean([r['hit'] for r in rows]),
                best=float(np.mean([r['best'] for r in rows])), med=float(np.mean([r['med'] for r in rows])),
                rng=float(np.median([r['rng'] for r in rows])), per=[r['best'] for r in rows])
