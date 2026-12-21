"""100-city TSP (5 instances). Reference: LKH (elkai, 10 runs). 10 reads per method."""
import sys, json, time, math, numpy as np
from multiprocessing import Pool
sys.path.insert(0, 'results')
import sa_fast as F
from deep_tsp import onehot_bqm

N = 100
def inst(s):
    P = np.random.default_rng(100000 + s).random((N, 2)); return np.linalg.norm(P[:, None] - P[None], axis=2)

def lkh(D):
    import elkai
    t = elkai.DistanceMatrix(np.round(D * 1e6).astype(int).tolist()).solve_tsp(runs=10)
    return float(sum(D[t[i], t[i + 1]] for i in range(len(t) - 1)))

def run(a):
    s, meth, enc, A, R, sw = a; D = inst(s); t = time.time(); seed = 31 * s + 7
    if meth == 'neal':
        import neal
        m = N - 1; bqm = onehot_bqm(D, A); tb = time.time() - t
        ss = neal.SimulatedAnnealingSampler().sample(bqm, num_reads=R, num_sweeps=sw, seed=seed)
        X = np.array([[x[i] for i in range(m * m)] for x in ss.samples()]).reshape(-1, m, m).astype(float)
        ok = (X.sum(1) == 1).all(1) & (X.sum(2) == 1).all(1)
        L = np.einsum('rpa,ab,rpb->r', X[:, :-1], D[1:, 1:], X[:, 1:]) + X[:, 0] @ D[0, 1:] + X[:, -1] @ D[1:, 0]
    elif enc == 'native2opt':
        rng = np.random.default_rng(seed); m = N - 1
        b0, b1 = F.betas('native', D, 0, m, 3.0, rng, 0.02 * D[np.triu_indices(N, 1)].mean())
        ok, L = F.sa_native_2opt(D, m, R, sw, b0, b1, seed)
    else:
        ok, L = F.solve(enc, D, A, R, sw, seed)
    ok = np.asarray(ok)
    return dict(seed=s, meth=meth, enc=enc, A=A, R=R, sweeps=sw, feas=float(ok.mean()),
                lens=[float(x) for x in np.asarray(L)[ok]], secs=time.time() - t)

if __name__ == '__main__':
    NI = 5
    jobs = []
    for s in range(NI):
        jobs += [(s, 'sa', 'native', 0.0, 10, 1000), (s, 'sa', 'native2opt', 0.0, 10, 1000)]
        for A in (0.5, 0.75, 1.0):
            jobs += [(s, 'sa', 'onehot', A, 10, 1000), (s, 'sa', 'dw', A, 10, 1000), (s, 'sa', 'binary', A, 10, 1000),
                     (s, 'neal', 'onehot', A, 10, 1000)]
    jobs.sort(key=lambda j: {'onehot': 0, 'dw': 0}.get(j[2], 1))
    F.solve('onehot', inst(0)[:8, :8], 1.0, 2, 2, 0)
    with Pool(4) as pool:
        res = []
        for r in pool.imap_unordered(run, jobs):
            res.append(r); print(r['meth'], r['enc'], r['A'], r['seed'], 'feas', r['feas'], 'best', min(r['lens']) if r['lens'] else None, round(r['secs']), 's', flush=True)
    ref = {s: lkh(inst(s)) for s in range(NI)}
    json.dump(dict(res=res, ref=ref), open('results/tsp100_results.json', 'w'))
    print('ref', ref); print('done')
