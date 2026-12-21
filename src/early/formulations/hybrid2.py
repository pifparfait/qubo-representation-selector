import numpy as np, ms_core as C, lattice2 as L, time, json, sys
from hybrid import sub_bqm, E
def lns(I, x0, K, rng, mode, sub=30, reads=100, sweeps=1000, tlimit=60):
    t0 = time.time(); xc = x0.copy(); ec = E(xc); d = K.shape[1]; r = 0
    while ec > 0 and time.time() - t0 < tlimit:
        r += 1; cols = rng.choice(d, size=min(sub, d), replace=False); Ks = K[:, cols]
        if mode == 'qubo':
            bqm, c, G = sub_bqm(xc, Ks)
            ss = C.SA.sample(bqm, num_reads=reads, num_sweeps=sweeps, seed=int(rng.integers(1 << 30)))
            Z = ss.record.sample[:, np.argsort(np.array(ss.variables))]; X = c + Z @ G.T
        else:   # same neighbourhood, random sampling with the same wall-clock per round
            X = []; tr = time.time()
            while time.time() - tr < 0.17: X.append(xc[:, None] + Ks @ rng.integers(-1, 3, size=(Ks.shape[1], 2000)))
            X = np.concatenate([x.T for x in X])
        e = E(X); i = int(np.argmin(e))
        if e[i] <= ec: xc, ec = X[i].astype(np.int64), e[i]
    assert np.all(I['A'] @ xc == I['b'])
    return bool(ec == 0), time.time() - t0, r
m = int(sys.argv[1]); modes = sys.argv[2].split(','); seeds = [int(s) for s in sys.argv[3].split(',')]; out = []
for I in C.family(m):
    x0, K = L.reduce_c(I, bkz=30)
    if set(np.unique(x0)) <= {0, 1}: continue
    row = dict(name=I['name'])
    for mode in modes:
        row[mode] = [lns(I, x0, K, np.random.default_rng(s), mode) for s in seeds]
    out.append(row); print(row, flush=True)
json.dump(out, open(f'hyb2_m{m}_{"-".join(modes)}.json', 'w'), indent=1, default=float)
