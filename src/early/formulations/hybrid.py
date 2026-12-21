import numpy as np, dimod, ms_core as C, lattice2 as L, time, json, sys
def sub_bqm(xc, Ks, lo=-1, bits=2):
    n, d = Ks.shape
    G = np.hstack([Ks[:, [k]] * (2**bb) for k in range(d) for bb in range(bits)]).astype(float)
    c = (xc + Ks @ np.full(d, lo)).astype(float)
    Q = G.T @ G; lin = np.diag(Q) + (2*c - 1) @ G
    bqm = dimod.BinaryQuadraticModel('BINARY'); N = G.shape[1]
    for i in range(N): bqm.add_linear(i, lin[i])
    iu = np.triu_indices(N, 1); nz = Q[iu] != 0
    bqm.add_quadratic_from(zip(iu[0][nz], iu[1][nz], 2*Q[iu][nz])); return bqm, c, G
E = lambda X: (X*(X-1)).sum(-1)
def hybrid(I, x0, K, rng, sub=30, rounds=60, reads=100, sweeps=1000, tlimit=120):
    t0 = time.time(); xc = x0.copy(); ec = E(xc); d = K.shape[1]; nvmax = 0
    for r in range(rounds):
        if ec == 0 or time.time() - t0 > tlimit: break
        cols = rng.choice(d, size=min(sub, d), replace=False)
        bqm, c, G = sub_bqm(xc, K[:, cols]); nvmax = max(nvmax, bqm.num_variables)
        ss = C.SA.sample(bqm, num_reads=reads, num_sweeps=sweeps, seed=int(rng.integers(1 << 30)))
        Z = ss.record.sample[:, np.argsort(np.array(ss.variables))]; X = c + Z @ G.T; e = E(X)
        i = int(np.argmin(e))
        if e[i] <= ec: xc, ec = X[i].astype(np.int64), e[i]
    assert np.all(I['A'] @ xc == I['b'])
    return ec == 0, time.time() - t0, r + 1, nvmax
if __name__ == '__main__':
    m = int(sys.argv[1]); out = []
    for I in C.family(m):
        t = time.time(); x0, K = L.reduce_c(I, bkz=30); tred = time.time() - t
        if set(np.unique(x0)) <= {0, 1}:
            out.append(dict(name=I['name'], by='BKZ-30', t=tred)); print(I['name'], 'BKZ-30 alone', f'{tred:.1f}s', flush=True); continue
        res = []
        for seed in (1, 2, 3):
            ok, th, nr, nv = hybrid(I, x0, K, np.random.default_rng(seed))
            res.append(dict(ok=bool(ok), t=tred + th, rounds=nr, nv=nv))
        out.append(dict(name=I['name'], by='hybrid', t_red=tred, runs=res, E0=int(E(x0))))
        print(I['name'], 'E0', int(E(x0)), [(r['ok'], round(r['t'], 1), r['rounds']) for r in res], 'vars QUBO', res[0]['nv'], flush=True)
    json.dump(out, open(f'hybrid_m{m}.json', 'w'), indent=1, default=float)
