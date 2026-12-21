"""Deep TSP tests: 20 instances per size (0-9 tuning, 10-19 test), tuned baselines.
Methods: native; one-hot / domain-wall / binary with a weight grid (sa_fast, numba); one-hot with
D-Wave's annealer (neal) at 1000 and 10000 sweeps; pilot passes (20 reads, 250 sweeps) for the selector."""
import sys, json, time, itertools, numpy as np
from multiprocessing import Pool
sys.path.insert(0, 'results')
import sa_fast as F
from tsp_big import held_karp_np

def inst(n, seed):  # seeds different from previous rounds
    P = np.random.default_rng(50000 + 97 * n + seed).random((n, 2)); return np.linalg.norm(P[:, None] - P[None], axis=2)

def onehot_bqm(D, Arel):
    import dimod
    n = len(D); m = n - 1; A = Arel * D.max(); v = lambda p, c: p * m + c
    lin = {}; quad = {}
    def addq(a, b, w):
        if a > b: a, b = b, a
        quad[(a, b)] = quad.get((a, b), 0.0) + w
    for p in range(m):
        for c in range(m): lin[v(p, c)] = -2 * A  # row and column: -A each
    for p in range(m):
        for c1, c2 in itertools.combinations(range(m), 2): addq(v(p, c1), v(p, c2), 2 * A)
    for c in range(m):
        for p1, p2 in itertools.combinations(range(m), 2): addq(v(p1, c), v(p2, c), 2 * A)
    for c in range(m):
        lin[v(0, c)] += D[0, c + 1]; lin[v(m - 1, c)] += D[c + 1, 0]
    for p in range(m - 1):
        for a in range(m):
            for b in range(m):
                if a != b: addq(v(p, a), v(p + 1, b), D[a + 1, b + 1])
    return dimod.BinaryQuadraticModel(lin, quad, 2 * m * A, 'BINARY')

def neal_run(D, Arel, R, sw, seed):
    import neal
    n = len(D); m = n - 1; bqm = onehot_bqm(D, Arel)
    ss = neal.SimulatedAnnealingSampler().sample(bqm, num_reads=R, num_sweeps=sw, seed=seed)
    X = np.array([[s[i] for i in range(m * m)] for s in ss.samples()]).reshape(-1, m, m).astype(float)
    ok = (X.sum(1) == 1).all(1) & (X.sum(2) == 1).all(1)
    Dp = D[1:, 1:]
    L = np.einsum('rpa,ab,rpb->r', X[:, :-1], Dp, X[:, 1:]) + X[:, 0] @ D[0, 1:] + X[:, -1] @ D[1:, 0]
    return ok, L

def run(a):
    n, s, meth, enc, A, R, sw, tag = a
    D = inst(n, s); t = time.time(); seed = s * 13 + 5 + (77 if tag == 'pilot' else 0)
    if meth == 'neal': ok, L = neal_run(D, A, R, sw, seed)
    else: ok, L = F.solve(enc, D, A, R, sw, seed)
    return dict(n=n, seed=s, meth=meth, enc=enc, A=A, sweeps=sw, tag=tag, R=R, feas=float(np.mean(ok)),
                lens=[float(x) for x in np.asarray(L)[np.asarray(ok)]], secs=time.time() - t)

GRID = {'onehot': (0.3, 0.5, 0.75, 1.0, 1.5), 'dw': (0.5, 1.0, 1.5), 'binary': (0.5, 1.0, 1.5)}
if __name__ == '__main__':
    sizes = [int(x) for x in sys.argv[1].split(',')]; NI = 20
    jobs = []
    for n in sizes:
        for s in range(NI):
            jobs.append((n, s, 'sa', 'native', 0.0, 100, 1000, 'full'))
            jobs.append((n, s, 'sa', 'native', 0.0, 20, 250, 'pilot'))
            for enc, As in GRID.items():
                for A in As:
                    jobs.append((n, s, 'sa', enc, A, 100, 1000, 'full'))
                    jobs.append((n, s, 'sa', enc, A, 20, 250, 'pilot'))
            for A in GRID['onehot']:
                jobs.append((n, s, 'neal', 'onehot', A, 100, 1000, 'full'))
            for A in (0.5, 0.75, 1.0):
                jobs.append((n, s, 'neal', 'onehot', A, 100, 10000, 'long'))
                jobs.append((n, s, 'sa', 'onehot', A, 100, 10000, 'long'))
    jobs.sort(key=lambda j: -(j[0] ** 2) * j[6] * j[5])
    F.solve('onehot', inst(8, 0), 1.0, 2, 2, 0)
    res = []
    with Pool(4) as pool:
        for r in pool.imap_unordered(run, jobs, chunksize=1):
            res.append(r)
            if len(res) % 100 == 0: print(len(res), '/', len(jobs), flush=True)
    opts = {f'{n}_{s}': held_karp_np(inst(n, s)) for n in sizes for s in range(NI)}
    json.dump(dict(res=res, opts=opts), open('results/deep_tsp_results.json', 'w'))
    print('done', len(res))
