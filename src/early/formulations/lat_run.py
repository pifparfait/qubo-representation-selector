import numpy as np, dimod, ms_core as C, lattice as L, time, json
def lattice_bqm(I, lo=-1, bits=2):
    x0, K = L.reduce(I); n, d = K.shape
    # lambda_k = lo + sum_b 2^b z_kb ; x = x0 + K lambda = c + G z
    G = np.hstack([K[:, [k]] * (2**bb) for k in range(d) for bb in range(bits)]).astype(float)
    c = (x0 + K @ np.full(d, lo)).astype(float)
    # E = sum_j x_j (x_j - 1) = z^T G^T G z + (2c-1)^T G z + const
    Q = G.T @ G; lin = np.diag(Q) + (2*c - 1) @ G
    bqm = dimod.BinaryQuadraticModel('BINARY'); N = G.shape[1]
    for i in range(N): bqm.add_linear(i, lin[i])
    for i in range(N):
        for j in range(i+1, N):
            if Q[i, j] != 0: bqm.add_quadratic(i, j, 2*Q[i, j])
    bqm.offset = float((c*(c-1)).sum()); return bqm, c, G
def run_lat(I, reads, sweeps, seed, **kw):
    bqm, c, G = lattice_bqm(I, **kw)
    ss = C.SA.sample(bqm, num_reads=reads, num_sweeps=sweeps, seed=seed)
    Z = np.array([[s[i] for i in range(G.shape[1])] for s in ss.samples()])
    X = c + Z @ G.T
    ok = np.all((X == 0) | (X == 1), axis=1)
    if ok.any(): assert np.all(I['A'] @ X[ok][0] == I['b'])
    return ok.mean(), bool(ok.any()), bqm.num_variables, bqm.num_interactions, C.coef_range(bqm)
def run_std(I, reads, sweeps, seed):
    r = C.evaluate(lambda J: C.quad_from_rows(J['A'], J['b'], J['n']), [I], reads=reads, sweeps=sweeps, seed0=seed)
    bqm = C.quad_from_rows(I['A'], I['b'], I['n'])
    return r['hit']/100, r['solved'] == 1, bqm.num_variables, bqm.num_interactions, C.coef_range(bqm)
out = {}
for m, reads, sweeps in ((3, 200, 2000), (4, 500, 5000), (5, 500, 5000), (6, 500, 5000)):
    F = C.family(m)
    for name, fn in (('standard', lambda I, s: run_std(I, reads, sweeps, s)),
                     ('box {-1..2}', lambda I, s: run_lat(I, reads, sweeps, s, lo=-1, bits=2)),
                     ('box {-2..1}', lambda I, s: run_lat(I, reads, sweeps, s, lo=-2, bits=2))):
        t = time.time(); R = [fn(I, 7+k) for k, I in enumerate(F)]
        res = dict(solved=sum(r[1] for r in R), n=len(F), hit=100*np.mean([r[0] for r in R]), nv=np.mean([r[2] for r in R]),
                   nq=np.mean([r[3] for r in R]), rng=float(np.median([r[4] for r in R])))
        out[f'm={m} {name}'] = res
        print(f'm={m} n={F[0]["n"]}', name, f"solved {res['solved']}/{res['n']} hit/read {res['hit']:.2f}% vars {res['nv']:.0f} coupl {res['nq']:.0f} rank {res['rng']:.0f} ({time.time()-t:.0f}s)", flush=True)
json.dump(out, open('lat_results.json', 'w'), indent=1, default=float)
