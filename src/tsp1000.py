"""TSP ablation at 100 and 1000 cities: LKH, pure classical 2-opt (no annealing), annealing in the permutation
representation with swaps and with 2-opt, and (for sizing only) the binary HUBO at 1000 cities."""
import sys, json, time, math, numpy as np
from multiprocessing import Pool
sys.path.insert(0, 'results')
import sa_fast as F

def inst(n, s):
    P = np.random.default_rng(100000 + s if n == 100 else 200000 + s).random((n, 2)); return np.linalg.norm(P[:, None] - P[None], axis=2)

def run(a):
    n, s, meth, R, sw = a; D = inst(n, s); t = time.time(); seed = 31 * s + 7; m = n - 1
    if meth == 'lkh':
        import elkai
        tt = elkai.DistanceMatrix(np.round(D * 1e6).astype(int).tolist()).solve_tsp(runs=10)
        L = [float(sum(D[tt[i], tt[i + 1]] for i in range(len(tt) - 1)))]
    elif meth == '2opt_pure':
        L = [F.two_opt_ls(D, seed + r) for r in range(R)]
    elif meth in ('sa_swap', 'sa_2opt'):
        rng = np.random.default_rng(seed)
        b0, b1 = F.betas('native', D, 0, m, 3.0, rng, 0.02 * D[np.triu_indices(n, 1)].mean())
        f = F.sa_native if meth == 'sa_swap' else F.sa_native_2opt
        L = list(f(D, m, R, sw, b0, b1, seed)[1])
    elif meth == 'binary':
        ok, LL = F.solve('binary', D, 1.0, R, sw, seed); L = list(np.asarray(LL)[np.asarray(ok)])
    return dict(n=n, seed=s, meth=meth, R=R, sweeps=sw, lens=[float(x) for x in L], secs=time.time() - t)

if __name__ == '__main__':
    jobs = []
    for s in range(5):
        jobs += [(100, s, 'lkh', 1, 0), (100, s, '2opt_pure', 10, 0), (100, s, 'sa_swap', 10, 1000), (100, s, 'sa_2opt', 10, 1000)]
    for s in range(3):
        jobs += [(1000, s, 'lkh', 1, 0), (1000, s, '2opt_pure', 4, 0), (1000, s, 'sa_swap', 2, 200), (1000, s, 'sa_2opt', 2, 1000),
                 (1000, s, 'binary', 1, 50)]
    jobs.sort(key=lambda j: -j[0])
    F.two_opt_ls(inst(100, 0)[:10, :10], 0)
    res = []
    with Pool(4) as pool:
        for r in pool.imap_unordered(run, jobs):
            res.append(r); print(r['n'], r['seed'], r['meth'], 'best', round(min(r['lens']), 4) if r['lens'] else None, round(r['secs'], 1), 's', flush=True)
    json.dump(res, open('results/tsp1000_results.json', 'w'))
    print('done')
