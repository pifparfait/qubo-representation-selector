"""Fast simulated annealing (numba) for TSP in the 4 representations.
Same semantics as tsp_enc.py: energy = length(X) + A*(penalties), X a position x city matrix
(city 0 fixed at position 0). One sweep = one flip attempt per bit (or per pair, for native)."""
import math, numpy as np, numba as nb

ONEHOT, DW, BINARY = 0, 1, 2

@nb.njit(cache=True)
def _dcost(X, D, m, p, c, delta):
    # change in length if X[p,c] += delta (free cities = indices 1..m of D)
    s = 0.0
    if p > 0:
        for b in range(m): s += D[b + 1, c + 1] * X[p - 1, b]
    else:
        s += D[0, c + 1]
    if p < m - 1:
        for b in range(m): s += D[c + 1, b + 1] * X[p + 1, b]
    else:
        s += D[c + 1, 0]
    return delta * s

@nb.njit(cache=True)
def _dpen(sumv, delta):
    return (sumv + delta - 1.0) ** 2 - (sumv - 1.0) ** 2

@nb.njit(cache=True)
def _decode_bits(enc, bits, m, k, X):
    X[:, :] = 0.0
    for p in range(m):
        if enc == ONEHOT:
            for c in range(m): X[p, c] = bits[p * m + c]
        elif enc == DW:
            prev = 1.0
            for c in range(m):
                cur = bits[p * (m - 1) + c] if c < m - 1 else 0.0
                X[p, c] = prev - cur; prev = cur
        else:
            v = 0
            for j in range(k): v += int(bits[p * k + j]) << j
            if v < m: X[p, v] = 1.0

@nb.njit(cache=True)
def _own(enc, bits, m, k, wdw):
    s = 0.0
    for p in range(m):
        if enc == DW:
            for j in range(1, m - 1): s += wdw * bits[p * (m - 1) + j] * (1.0 - bits[p * (m - 1) + j - 1])
        elif enc == BINARY:
            v = 0
            for j in range(k): v += int(bits[p * k + j]) << j
            if v >= m: s += 1.0
    return s

@nb.njit(cache=True)
def energy(enc, bits, D, A, m, k, wdw):
    X = np.zeros((m, m)); _decode_bits(enc, bits, m, k, X)
    L = D[0, 0]
    L = 0.0
    for c in range(m): L += D[0, c + 1] * X[0, c] + X[m - 1, c] * D[c + 1, 0]
    for p in range(m - 1):
        for a in range(m):
            if X[p, a] != 0.0:
                for b in range(m): L += X[p, a] * D[a + 1, b + 1] * X[p + 1, b]
    pen = 0.0
    for c in range(m):
        s = 0.0
        for p in range(m): s += X[p, c]
        pen += (s - 1.0) ** 2
    if enc == ONEHOT:
        for p in range(m):
            s = 0.0
            for c in range(m): s += X[p, c]
            pen += (s - 1.0) ** 2
    return L + A * (pen + _own(enc, bits, m, k, wdw)), L

@nb.njit(cache=True)
def _flip_delta(enc, bits, X, col, row, D, A, m, k, wdw, i, ch_p, ch_c, ch_d):
    """Returns the energy change of flipping bit i and fills in the changes of X (up to 2)."""
    nch = 0; own = 0.0
    if enc == ONEHOT:
        p = i // m; c = i % m; d = 1.0 - 2.0 * bits[i]
        ch_p[0] = p; ch_c[0] = c; ch_d[0] = d; nch = 1
        own = _dpen(row[p], d)
    elif enc == DW:
        p = i // (m - 1); j = i % (m - 1); s = 1.0 - 2.0 * bits[i]
        ch_p[0] = p; ch_c[0] = j; ch_d[0] = -s
        ch_p[1] = p; ch_c[1] = j + 1; ch_d[1] = s; nch = 2
        base = p * (m - 1)
        # extra wall: terms (j) with (j-1) and (j+1) with (j)
        if j >= 1: own += wdw * s * (1.0 - bits[base + j - 1])
        if j + 1 <= m - 2: own += wdw * bits[base + j + 1] * (-s)
    else:
        p = i // k; j = i % k
        v = 0
        for t in range(k): v += int(bits[p * k + t]) << t
        v2 = v ^ (1 << j)
        if v < m:
            ch_p[nch] = p; ch_c[nch] = v; ch_d[nch] = -1.0; nch += 1
        if v2 < m:
            ch_p[nch] = p; ch_c[nch] = v2; ch_d[nch] = 1.0; nch += 1
        own = (1.0 if v2 >= m else 0.0) - (1.0 if v >= m else 0.0)
    dE = A * own
    for t in range(nch):
        dE += _dcost(X, D, m, ch_p[t], ch_c[t], ch_d[t]) + A * _dpen(col[ch_c[t]], ch_d[t])
    # interaction between the two changes (same row p -> no cross cost; different columns)
    return dE, nch

@nb.njit(cache=True)
def sa_bits(enc, D, A, m, R, sweeps, beta0, beta1, wdw, seed):
    np.random.seed(seed)
    k = int(math.ceil(math.log2(m)))
    nbits = m * m if enc == ONEHOT else (m * (m - 1) if enc == DW else m * k)
    feas = np.zeros(R, np.bool_); Ls = np.zeros(R)
    ch_p = np.zeros(2, np.int64); ch_c = np.zeros(2, np.int64); ch_d = np.zeros(2)
    X = np.zeros((m, m)); col = np.zeros(m); row = np.zeros(m)
    for r in range(R):
        bits = (np.random.random(nbits) < 0.5).astype(np.float64)
        _decode_bits(enc, bits, m, k, X)
        for c in range(m): col[c] = X[:, c].sum()
        for p in range(m): row[p] = X[p, :].sum()
        for s in range(sweeps):
            beta = beta0 * (beta1 / beta0) ** (s / max(sweeps - 1, 1))
            for i in range(nbits):
                dE, nch = _flip_delta(enc, bits, X, col, row, D, A, m, k, wdw, i, ch_p, ch_c, ch_d)
                if dE <= 0.0 or np.random.random() < math.exp(-beta * dE):
                    bits[i] = 1.0 - bits[i]
                    for t in range(nch):
                        X[ch_p[t], ch_c[t]] += ch_d[t]; col[ch_c[t]] += ch_d[t]; row[ch_p[t]] += ch_d[t]
        ok = _own(enc, bits, m, k, 1.0) == 0.0
        for c in range(m):
            if col[c] != 1.0: ok = False
        for p in range(m):
            if row[p] != 1.0: ok = False
            for c in range(m):
                if X[p, c] != 0.0 and X[p, c] != 1.0: ok = False
        feas[r] = ok
        _, Ls[r] = energy(enc, bits, D, A, m, k, wdw)
    return feas, Ls

@nb.njit(cache=True)
def _tour(D, perm, m):
    L = D[0, perm[0] + 1] + D[perm[m - 1] + 1, 0]
    for p in range(m - 1): L += D[perm[p] + 1, perm[p + 1] + 1]
    return L

@nb.njit(cache=True)
def _edges_at(D, perm, m, i, j):
    # sum of edges touching positions i or j (without double counting)
    s = 0.0
    for p in range(-1, m):  # edge (p, p+1), with p=-1 and p=m-1 connecting to city 0
        if p == i - 1 or p == i or p == j - 1 or p == j:
            a = 0 if p == -1 else perm[p] + 1
            b = 0 if p + 1 == m else perm[p + 1] + 1
            s += D[a, b]
    return s

@nb.njit(cache=True)
def sa_native(D, m, R, sweeps, beta0, beta1, seed):
    np.random.seed(seed)
    Ls = np.zeros(R)
    for r in range(R):
        perm = np.random.permutation(m)
        for s in range(sweeps):
            beta = beta0 * (beta1 / beta0) ** (s / max(sweeps - 1, 1))
            for i in range(m):
                for j in range(i + 1, m):
                    before = _edges_at(D, perm, m, i, j)
                    perm[i], perm[j] = perm[j], perm[i]
                    dE = _edges_at(D, perm, m, i, j) - before
                    if not (dE <= 0.0 or np.random.random() < math.exp(-beta * dE)):
                        perm[i], perm[j] = perm[j], perm[i]
        Ls[r] = _tour(D, perm, m)
    return np.ones(R, np.bool_), Ls

def betas(enc, D, A, m, wdw, rng, cold_scale):
    """Same as tsp_enc: hot temperature from the 95th percentile of random jumps; common cold temperature."""
    k = math.ceil(math.log2(m)); ds = []
    if enc == 'native':
        for _ in range(200):
            perm = rng.permutation(m); i, j = sorted(rng.choice(m, 2, replace=False))
            p2 = perm.copy(); p2[[i, j]] = p2[[j, i]]
            ds.append(abs(_tour(D, p2, m) - _tour(D, perm, m)))
    else:
        e = {'onehot': ONEHOT, 'dw': DW, 'binary': BINARY}[enc]
        nbits = m * m if e == ONEHOT else (m * (m - 1) if e == DW else m * k)
        for _ in range(200):
            b = (rng.random(nbits) < 0.5).astype(float); i = rng.integers(nbits)
            E1, _ = energy(e, b, D, A, m, k, wdw); b[i] = 1 - b[i]; E2, _ = energy(e, b, D, A, m, k, wdw)
            ds.append(abs(E2 - E1))
    ds = np.array(ds); ds = ds[ds > 1e-9]
    b0 = math.log(2) / np.percentile(ds, 95); b1 = math.log(100) / cold_scale
    return b0, max(b1, b0)

def solve(enc, D, Arel, R, sweeps, seed, wdw=3.0):
    n = len(D); m = n - 1; rng = np.random.default_rng(seed)
    cold = 0.02 * D[np.triu_indices(n, 1)].mean(); A = Arel * D.max()
    b0, b1 = betas(enc, D, A, m, wdw, rng, cold)
    if enc == 'native': return sa_native(D, m, R, sweeps, b0, b1, seed)
    e = {'onehot': ONEHOT, 'dw': DW, 'binary': BINARY}[enc]
    return sa_bits(e, D, A, m, R, sweeps, b0, b1, wdw, seed)

@nb.njit(cache=True)
def sa_native_2opt(D, m, R, sweeps, beta0, beta1, seed):
    """Native with a 2-opt move (reverse a segment): also preserves the permutation."""
    np.random.seed(seed); Ls = np.zeros(R)
    for r in range(R):
        perm = np.random.permutation(m)
        tour = np.zeros(m + 1, np.int64)  # city 0 at position 0
        for p in range(m): tour[p + 1] = perm[p] + 1
        n = m + 1
        for s in range(sweeps):
            beta = beta0 * (beta1 / beta0) ** (s / max(sweeps - 1, 1))
            for _ in range(m * (m - 1) // 2):
                i = np.random.randint(1, n); j = np.random.randint(1, n)
                if i == j: continue
                if i > j: i, j = j, i
                a = tour[i - 1]; b = tour[i]; c = tour[j]; d = tour[(j + 1) % n]
                dE = D[a, c] + D[b, d] - D[a, b] - D[c, d]
                if dE <= 0.0 or np.random.random() < math.exp(-beta * dE):
                    lo = i; hi = j
                    while lo < hi:
                        t = tour[lo]; tour[lo] = tour[hi]; tour[hi] = t; lo += 1; hi -= 1
        L = 0.0
        for p in range(n): L += D[tour[p], tour[(p + 1) % n]]
        Ls[r] = L
    return np.ones(R, np.bool_), Ls

@nb.njit(cache=True)
def two_opt_ls(D, seed):
    """Pure classical 2-opt: random start and local improvement (first improvement) until a local optimum. No annealing."""
    np.random.seed(seed); n = D.shape[0]
    tour = np.zeros(n, np.int64); tour[1:] = np.random.permutation(n - 1) + 1
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                a = tour[i - 1]; b = tour[i]; c = tour[j]; d = tour[(j + 1) % n]
                if D[a, c] + D[b, d] - D[a, b] - D[c, d] < -1e-12:
                    lo = i; hi = j
                    while lo < hi:
                        t = tour[lo]; tour[lo] = tour[hi]; tour[hi] = t; lo += 1; hi -= 1
                    improved = True
    L = 0.0
    for p in range(n): L += D[tour[p], tour[(p + 1) % n]]
    return L
