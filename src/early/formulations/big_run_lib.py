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
