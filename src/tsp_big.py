"""Larger TSP with the 4 representations (sa_fast.py, numba) + pilot passes for the selector.
n<=20: exact optimum (Held-Karp). n>20: reference = best tour found by any method."""
import sys, json, time, numpy as np
from multiprocessing import Pool
sys.path.insert(0, 'results')
import sa_fast as F

def held_karp_np(D):
    n = len(D); m = n - 1; Dm = D[1:, 1:]
    C = np.full((1 << m, m), np.inf)
    for k in range(m): C[1 << k, k] = D[0, k + 1]
    masks = np.arange(1 << m); pc = np.array([bin(x).count('1') for x in masks])
    for s in range(2, m + 1):
        S = masks[pc == s]
        for k in range(m):
            Sk = S[(S >> k) & 1 == 1]; prev = Sk & ~(1 << k)
            C[Sk, k] = (C[prev] + Dm[:, k][None]).min(1)
    return float((C[(1 << m) - 1] + D[1:, 0]).min())

def inst(n, seed):
    P = np.random.default_rng(1000 + seed).random((n, 2)); return np.linalg.norm(P[:, None] - P[None], axis=2)

def run(a):
    n, seed, enc, A, R, sw, tag = a
    D = inst(n, seed); t = time.time()
    ok, L = F.solve(enc, D, A, R, sw, seed * 7 + 1 + (99 if tag == 'pilot' else 0))
    return dict(n=n, seed=seed, enc=enc, A=A, tag=tag, feas=float(ok.mean()),
                lens=[float(x) for x in L[ok]], secs=time.time() - t)

CONF = {8: (10, (0.5, 1.0, 1.5)), 10: (10, (0.5, 1.0, 1.5)), 12: (10, (0.5, 1.0, 1.5)),
        15: (10, (0.5, 1.0, 1.5)), 20: (10, (0.5, 1.0, 1.5)), 30: (5, (0.5, 1.0)), 50: (5, (0.5, 1.0))}

if __name__ == '__main__':
    sizes = [int(x) for x in sys.argv[1].split(',')]
    jobs = []
    for n in sizes:
        NI, As = CONF[n]
        for s in range(NI):
            for tag, R, sw in (('full', 100, 1000), ('pilot', 20, 100)):
                jobs.append((n, s, 'native', 0.0, R, sw, tag))
                for enc in ('onehot', 'dw', 'binary'):
                    for A in As: jobs.append((n, s, enc, A, R, sw, tag))
    jobs.sort(key=lambda j: -(j[0] ** 3) * j[5])
    F.solve('onehot', inst(8, 0), 1.0, 2, 2, 0)  # compiles
    res = []
    with Pool(4) as pool:
        for r in pool.imap_unordered(run, jobs):
            res.append(r)
            if len(res) % 50 == 0: print(len(res), '/', len(jobs), flush=True)
    opts = {}
    for n in sizes:
        for s in range(CONF[n][0]):
            opts[f'{n}_{s}'] = held_karp_np(inst(n, s)) if n <= 20 else None
    json.dump(dict(res=res, opts=opts), open(f'results/tsp_big_{"_".join(map(str,sizes))}.json', 'w'))
    print('done', len(res))
