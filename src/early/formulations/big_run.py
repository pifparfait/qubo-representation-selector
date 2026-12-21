import numpy as np, dimod, ms_core as C, lattice2 as L, time, json, sys
def lat_bqm(x0, K, lo=-1, bits=2):
    n, d = K.shape
    G = np.hstack([K[:, [k]] * (2**bb) for k in range(d) for bb in range(bits)]).astype(float)
    c = (x0 + K @ np.full(d, lo)).astype(float)
    Q = G.T @ G; lin = np.diag(Q) + (2*c - 1) @ G
    bqm = dimod.BinaryQuadraticModel('BINARY'); N = G.shape[1]
    for i in range(N): bqm.add_linear(i, lin[i])
    iu = np.triu_indices(N, 1); nzm = Q[iu] != 0
    bqm.add_quadratic_from(zip(iu[0][nzm], iu[1][nzm], 2*Q[iu][nzm]))
    return bqm, c, G
def solve_lat(I, x0, K, reads, sweeps, seed):
    bqm, c, G = lat_bqm(x0, K)
    ss = C.SA.sample(bqm, num_reads=reads, num_sweeps=sweeps, seed=seed)
    Z = ss.record.sample[:, np.argsort(np.array(ss.variables))]
    X = c + Z @ G.T; ok = np.all((X == 0) | (X == 1), axis=1)
    return ok.mean(), bool(ok.any()), bqm.num_variables, bqm.num_interactions
def solve_std(I, reads, sweeps, seed, norm=False):
    A, b = I['A'].astype(float), I['b'].astype(float)
    if norm: s = np.linalg.norm(A, axis=1); A, b = A/s[:, None], b/s
    bqm = C.quad_from_rows(A, b, I['n'])
    ss = C.SA.sample(bqm, num_reads=reads, num_sweeps=sweeps, seed=seed)
    X = ss.record.sample[:, np.argsort(np.array(ss.variables))]
    ok = np.all(X @ I['A'].T == I['b'], axis=1)
    return ok.mean(), bool(ok.any()), bqm.num_variables, bqm.num_interactions
READS, SWEEPS = 300, 5000
out = {}
for m in (5, 6, 7, 8):
    F = C.family(m); pre = {}
    for I in F:
        pre[I['name']] = {'lll': L.reduce(I), 'bkz': L.reduce_c(I, bkz=20)}
    for name in ('standard', 'standard normalized', 'lattice LLL', 'lattice BKZ centred'):
        t = time.time(); per_seed = []
        for seed in (1, 2, 3):
            R = []
            for k, I in enumerate(F):
                s = seed*1000 + k
                if name == 'standard': R.append(solve_std(I, READS, SWEEPS, s))
                elif name == 'standard normalized': R.append(solve_std(I, READS, SWEEPS, s, norm=True))
                elif name == 'lattice LLL': R.append(solve_lat(I, *pre[I['name']]['lll'], READS, SWEEPS, s))
                else: R.append(solve_lat(I, *pre[I['name']]['bkz'], READS, SWEEPS, s))
            per_seed.append(R)
        solved = [sum(r[1] for r in R) for R in per_seed]
        hit = [100*np.mean([r[0] for r in R]) for R in per_seed]
        res = dict(solved=solved, hit=hit, nv=float(np.mean([r[2] for r in per_seed[0]])), nq=float(np.mean([r[3] for r in per_seed[0]])))
        if name == 'lattice BKZ centred':
            res['pre_solved'] = sum(set(np.unique(pre[I['name']]['bkz'][0])) <= {0, 1} for I in F)
        out[f'm={m} {name}'] = res
        print(f'm={m} n={F[0]["n"]} {name}: solved per seed {solved} of 12, hit/read {np.mean(hit):.3f}%, vars {res["nv"]:.0f}, coupl {res["nq"]:.0f}', res.get('pre_solved', ''), f'({time.time()-t:.0f}s)', flush=True)
        json.dump(out, open('big_results.json', 'w'), indent=1, default=float)
