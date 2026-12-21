"""Deep GAP tests: 20 instances per size (0-9 tuning, 10-19 test). (A, k) grid for the
penalized representations, one-hot also with neal and with 10x sweeps; native and hard capacity; pilots."""
import sys, json, time, math, itertools, numpy as np
from multiprocessing import Pool
sys.path.insert(0, 'results')
import gap_enc as G

SIZES = {'30x6': (30, 6), '50x8': (50, 8), '100x10': (100, 10)}
def insts(key):
    J, M = SIZES[key]; rng = np.random.default_rng(90000 + J * 7 + M)
    return [G.gen(rng, J, M) for _ in range(20)]
_cache = {}
def inst(key, s):
    if key not in _cache: _cache[key] = insts(key)
    return _cache[key][s]

def neal_run(I, A, k, R, sw, seed):
    import neal, dimod
    c, Apen, l1, l2 = G.params(I, A, k); J, M, w, cap = I['J'], I['M'], I['w'].astype(float), I['cap'].astype(float)
    v = lambda j, m: j * M + m; lin = {}; quad = {}; off = 0.0
    def q(a, b, x):
        if a > b: a, b = b, a
        quad[(a, b)] = quad.get((a, b), 0.0) + x
    for j in range(J):
        for m in range(M): lin[v(j, m)] = c[j, m] - Apen
        for m1, m2 in itertools.combinations(range(M), 2): q(v(j, m1), v(j, m2), 2 * Apen)
        off += Apen
    for m in range(M):  # -l1*(C-L) + l2*(C-L)^2, L = sum w x
        C = cap[m]; off += -l1 * C + l2 * C * C
        for j in range(J):
            lin[v(j, m)] += l1 * w[j] + l2 * (w[j] ** 2 - 2 * C * w[j])
        for j1, j2 in itertools.combinations(range(J), 2): q(v(j1, m), v(j2, m), 2 * l2 * w[j1] * w[j2])
    bqm = dimod.BinaryQuadraticModel(lin, quad, off, 'BINARY')
    ss = neal.SimulatedAnnealingSampler().sample(bqm, num_reads=R, num_sweeps=sw, seed=seed)
    X = np.array([[s[i] for i in range(J * M)] for s in ss.samples()]).reshape(-1, J, M)
    ok = (X.sum(2) == 1).all(1) & ((X * w[None, :, None]).sum(1) <= cap[None] + 1e-9).all(1)
    return ok, (X * I['cost'][None]).sum((1, 2)).astype(float)

def run(a):
    key, s, meth, enc, A, k, R, sw, tag = a
    I = inst(key, s); t = time.time(); seed = s * 17 + 3 + (55 if tag == 'pilot' else 0)
    if meth == 'neal': ok, cc = neal_run(I, A, k, R, sw, seed)
    else: ok, cc = G.solve(enc, I, R, sw, seed, A=A, k=k)
    ok = np.asarray(ok)
    return dict(size=key, seed=s, meth=meth, enc=enc, A=A, k=k, sweeps=sw, tag=tag, R=R, feas=float(ok.mean()),
                costs=[float(x) for x in np.asarray(cc)[ok]], secs=time.time() - t)

GRID = [(A, k) for A in (0.25, 0.5, 1.0) for k in (0.1, 0.3, 1.0)]
if __name__ == '__main__':
    keys = sys.argv[1].split(',')
    opts = {}
    for key in keys:
        for s in range(20): opts[f'{key}_{s}'] = G.opt(inst(key, s), tl=120)
        print('opts', key, flush=True)
    jobs = []
    for key in keys:
        for s in range(20):
            for enc in ('native', 'hard'):
                jobs += [(key, s, 'sa', enc, 0.5, 0.3, 100, 1000, 'full'), (key, s, 'sa', enc, 0.5, 0.3, 20, 250, 'pilot')]
            for enc in ('onehot', 'dw', 'binary'):
                for A, k in GRID:
                    jobs += [(key, s, 'sa', enc, A, k, 100, 1000, 'full'), (key, s, 'sa', enc, A, k, 20, 250, 'pilot')]
            for A, k in GRID: jobs.append((key, s, 'neal', 'onehot', A, k, 100, 1000, 'full'))
            for A, k in ((0.5, 0.3), (0.25, 0.3), (0.5, 1.0)):
                jobs += [(key, s, 'neal', 'onehot', A, k, 100, 10000, 'long'), (key, s, 'sa', 'onehot', A, k, 100, 10000, 'long')]
    jobs.sort(key=lambda j: -SIZES[j[0]][0] * SIZES[j[0]][1] * j[7] * j[6])
    res = []
    with Pool(4) as pool:
        for r in pool.imap_unordered(run, jobs, chunksize=1):
            res.append(r)
            if len(res) % 200 == 0: print(len(res), '/', len(jobs), flush=True)
    json.dump(dict(res=res, opts=opts), open('results/deep_gap_results.json', 'w'))
    print('done', len(res))
