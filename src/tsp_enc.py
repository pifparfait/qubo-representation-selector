"""Comparison of TSP encodings (city 0 fixed, m = n-1 free positions).
Same simulated annealing (Metropolis, R vectorized reads) for all:
  onehot  : standard QUBO, m*m bits, row+column penalties
  dw      : domain-wall (Chancellor 2019), m*(m-1) bits, QUBO
  binary  : binary/log encoding (Glos et al. 2022), m*ceil(log2 m) bits, HUBO
  native  : permutation space (analogous to an XY mixer / CQM): no penalty
"""
import itertools, math, json, sys, time
import numpy as np
from multiprocessing import Pool

def held_karp(D):
    n = len(D); C = {}
    for k in range(1, n): C[(1 << k, k)] = D[0, k]
    for s in range(2, n):
        for sub in itertools.combinations(range(1, n), s):
            bits = sum(1 << b for b in sub)
            for k in sub:
                prev = bits & ~(1 << k)
                C[(bits, k)] = min(C[(prev, m)] + D[m, k] for m in sub if m != k)
    full = (1 << n) - 2
    return min(C[(full, k)] + D[k, 0] for k in range(1, n))

def tour_len(D, X):
    """X: (R, m, m) position x city matrix (cities 1..n-1); exact polynomial."""
    Dp = D[1:, 1:]
    c = np.einsum('rpa,ab,rpb->r', X[:, :-1], Dp, X[:, 1:])  # p -> p+1
    c += X[:, 0] @ D[0, 1:] + X[:, -1] @ D[1:, 0]
    return c

# ---------- decoders bits -> X (R,m,m) and their own penalty ----------
def X_onehot(b, m): return b.reshape(-1, m, m), 0.0
DW_W = [3.0]  # relative weight of the domain-wall consistency penalty
def X_dw(b, m):
    d = b.reshape(-1, m, m - 1)
    R = d.shape[0]
    ext = np.concatenate([np.ones((R, m, 1)), d, np.zeros((R, m, 1))], axis=2)
    X = ext[:, :, :-1] - ext[:, :, 1:]
    pen = DW_W[0] * (d[:, :, 1:] * (1 - d[:, :, :-1])).sum(axis=(1, 2))  # extra wall (own weight)
    return X, pen
def X_bin(b, m):
    k = math.ceil(math.log2(m)); R = b.shape[0]
    bb = b.reshape(R, m, k)
    v = (bb * (1 << np.arange(k))).sum(-1).astype(int)
    X = (v[..., None] == np.arange(m)).astype(float)
    pen = (v >= m).sum(-1).astype(float)
    return X, pen

ENC = {'onehot': (X_onehot, lambda m: m * m),
       'dw': (X_dw, lambda m: m * (m - 1)),
       'binary': (X_bin, lambda m: m * math.ceil(math.log2(m)))}

def energy(enc, b, D, A, m):
    X, own = ENC[enc][0](b, m)
    if enc == 'onehot':
        rowpen = ((X.sum(2) - 1) ** 2).sum(1)
    else:
        rowpen = 0.0  # row guaranteed by the encoding (if valid)
    colpen = ((X.sum(1) - 1) ** 2).sum(1)
    return tour_len(D, X) + A * (rowpen + colpen + own), X

COLD = {}
def schedule(e_deltas, sweeps):
    # hot: depends on the encoding (95th percentile of random jumps)
    # cold: the same for all, set by the scale of the objective (2% of the mean distance)
    big = np.percentile(e_deltas, 95)
    b0, b1 = math.log(2) / big, math.log(100) / COLD['scale']
    return np.geomspace(b0, max(b1, b0), sweeps)

def sa_bits(enc, D, A, m, R, sweeps, rng):
    nb = ENC[enc][1](m)
    b = rng.integers(0, 2, (R, nb)).astype(float)
    E, _ = energy(enc, b, D, A, m)
    # estimate deltas for the temperature schedule
    ds = []
    for k in rng.integers(0, nb, 20):
        b2 = b.copy(); b2[:, k] = 1 - b2[:, k]
        ds.append(np.abs(energy(enc, b2, D, A, m)[0] - E))
    ds = np.concatenate(ds); ds = ds[ds > 1e-9]
    betas = schedule(ds, sweeps)
    for beta in betas:
        for k in range(nb):
            b[:, k] = 1 - b[:, k]
            E2, _ = energy(enc, b, D, A, m)
            acc = rng.random(R) < np.exp(-beta * np.clip(E2 - E, 0, None))
            b[~acc, k] = 1 - b[~acc, k]
            E = np.where(acc, E2, E)
    X, own = ENC[enc][0](b, m)
    ok = (np.abs(X.sum(1) - 1).sum(1) == 0) & (np.abs(X.sum(2) - 1).sum(1) == 0) & (np.abs(X).max((1, 2)) <= 1) & (np.atleast_1d(own) == 0)
    L = tour_len(D, X)
    return ok, L

def sa_native(D, m, R, sweeps, rng):
    perm = np.array([rng.permutation(m) for _ in range(R)])
    def L(P):
        X = (P[..., None] == np.arange(m)).astype(float); return tour_len(D, X)
    E = L(perm)
    pairs = list(itertools.combinations(range(m), 2))
    ds = []
    for _ in range(20):
        i, j = pairs[rng.integers(len(pairs))]; P2 = perm.copy(); P2[:, [i, j]] = P2[:, [j, i]]
        ds.append(np.abs(L(P2) - E))
    ds = np.concatenate(ds); ds = ds[ds > 1e-9]
    betas = schedule(ds, sweeps)
    idx = np.arange(R)
    for beta in betas:
        for i, j in pairs:
            P2 = perm.copy(); P2[:, [i, j]] = P2[:, [j, i]]
            E2 = L(P2)
            acc = rng.random(R) < np.exp(-beta * np.clip(E2 - E, 0, None))
            perm[acc] = P2[acc]; E = np.where(acc, E2, E)
    return np.ones(R, bool), E

def job(args):
    n, seed, enc, A, R, sweeps = args
    rng0 = np.random.default_rng(1000 + seed)
    P = rng0.random((n, 2)); D = np.linalg.norm(P[:, None] - P[None], axis=2)
    opt = held_karp(D); m = n - 1
    COLD['scale'] = 0.02 * D[np.triu_indices(n, 1)].mean()
    rng = np.random.default_rng(seed * 7 + 1)
    t = time.time()
    if enc == 'native': ok, L = sa_native(D, m, R, sweeps, rng)
    else: ok, L = sa_bits(enc, D, A * D.max(), m, R, sweeps, rng)
    hit = ok & (L <= opt + 1e-6)
    return dict(n=n, seed=seed, enc=enc, A=A, feas=float(ok.mean()), p_opt=float(hit.mean()),
                best_gap=float(100 * (L[ok].min() - opt) / opt) if ok.any() else None, secs=time.time() - t)

if __name__ == '__main__':
    R, SW = 100, int(sys.argv[1]) if len(sys.argv) > 1 else 300
    jobs = []
    for n in (8, 10):
        for s in range(10):
            jobs.append((n, s, 'native', 0, R, SW))
            for enc in ('onehot', 'dw', 'binary'):
                for A in (0.5, 1.0, 1.5, 2.5):
                    jobs.append((n, s, enc, A, R, SW))
    with Pool(4) as pool: res = pool.map(job, jobs)
    json.dump(res, open('results/tsp_results.json', 'w'), indent=1)
    print('done', len(res))
