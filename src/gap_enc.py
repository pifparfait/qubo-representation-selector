"""Scheduling GAP (J tasks, M machines, capacity) with 5 representations and the same annealer (numba).
All use the best QUBO of the prototype (G2_centred: shifted cost + unbalanced penalty
centred on the expected slack, A=0.5, k=0.3) for the capacity; they differ in how they handle 'one machine per task':
  onehot  : M bits/task, penalty (QUBO)
  dw      : M-1 bits/task, domain-wall (QUBO)
  binary  : ceil(log2 M) bits/task (HUBO because of the capacity)
  native  : one integer variable per task (XY mixer / CQM), capacity penalized the same way
  hard    : additionally the capacity as a hard constraint (feasible moves only; CQM-like)"""
import math, sys, json, time, numpy as np, numba as nb
from multiprocessing import Pool

def gen(rng, J, M, tight=1.1):
    w = rng.integers(2, 10, size=J); cost = rng.integers(1, 31, size=(J, M))
    cap = np.full(M, int(math.ceil(w.sum() * tight / M)))
    return dict(w=w, cost=cost, cap=cap, J=J, M=M)

def opt(I, tl=120):
    from scipy.optimize import milp, LinearConstraint, Bounds
    J, M, w, cost, cap = I['J'], I['M'], I['w'], I['cost'], I['cap']; n = J * M
    A1 = np.zeros((J, n)); A2 = np.zeros((M, n))
    for j in range(J):
        for m in range(M): A1[j, j * M + m] = 1; A2[m, j * M + m] = w[j]
    r = milp(cost.reshape(-1).astype(float), constraints=[LinearConstraint(A1, 1, 1), LinearConstraint(A2, -np.inf, cap)],
             integrality=np.ones(n), bounds=Bounds(0, 1), options=dict(time_limit=tl))
    return float(r.fun), bool(r.status == 0)

def params(I, A=0.5, k=0.3):
    cs = float(I['cost'].max()); wm = float(I['w'].mean())
    hs = float(I['cap'].sum() - I['w'].sum()) / I['M']
    l2 = k * cs / wm ** 2; l1 = 2 * l2 * max(hs, 0.5)
    c = (I['cost'] - I['cost'].min(1, keepdims=True)).astype(float)
    return c, A * cs, l1, l2

ONEHOT, DW, BINARY = 0, 1, 2

@nb.njit(cache=True)
def P(load, C, l1, l2):  # unbalanced penalty: -l1*h + l2*h^2, h = C - load
    h = C - load
    return -l1 * h + l2 * h * h

@nb.njit(cache=True)
def nbits_of(enc, J, M, k):
    return J * M if enc == ONEHOT else (J * (M - 1) if enc == DW else J * k)

@nb.njit(cache=True)
def decode(enc, bits, J, M, k, X):
    X[:, :] = 0.0
    for j in range(J):
        if enc == ONEHOT:
            for m in range(M): X[j, m] = bits[j * M + m]
        elif enc == DW:
            prev = 1.0
            for m in range(M):
                cur = bits[j * (M - 1) + m] if m < M - 1 else 0.0
                X[j, m] = prev - cur; prev = cur
        else:
            v = 0
            for t in range(k): v += int(bits[j * k + t]) << t
            if v < M: X[j, v] = 1.0

@nb.njit(cache=True)
def sa_bits(enc, c, w, cap, Apen, l1, l2, J, M, R, sweeps, b0, b1, wdw, seed):
    np.random.seed(seed); k = int(math.ceil(math.log2(M))); nb_ = nbits_of(enc, J, M, k)
    X = np.zeros((J, M)); load = np.zeros(M); row = np.zeros(J)
    ch_j = np.zeros(2, np.int64); ch_m = np.zeros(2, np.int64); ch_d = np.zeros(2)
    out_ok = np.zeros(R, np.bool_); out_c = np.zeros(R)
    for r in range(R):
        bits = (np.random.random(nb_) < 0.5).astype(np.float64)
        decode(enc, bits, J, M, k, X)
        for m in range(M): load[m] = (X[:, m] * w).sum()
        for j in range(J): row[j] = X[j].sum()
        for s in range(sweeps):
            beta = b0 * (b1 / b0) ** (s / max(sweeps - 1, 1))
            for i in range(nb_):
                nch = 0; own = 0.0
                if enc == ONEHOT:
                    j = i // M; m = i % M; d = 1.0 - 2.0 * bits[i]
                    ch_j[0] = j; ch_m[0] = m; ch_d[0] = d; nch = 1
                    own = (row[j] + d - 1.0) ** 2 - (row[j] - 1.0) ** 2
                elif enc == DW:
                    j = i // (M - 1); t = i % (M - 1); sg = 1.0 - 2.0 * bits[i]; base = j * (M - 1)
                    ch_j[0] = j; ch_m[0] = t; ch_d[0] = -sg; ch_j[1] = j; ch_m[1] = t + 1; ch_d[1] = sg; nch = 2
                    if t >= 1: own += wdw * sg * (1.0 - bits[base + t - 1])
                    if t + 1 <= M - 2: own += wdw * bits[base + t + 1] * (-sg)
                else:
                    j = i // k; t = i % k; v = 0
                    for q in range(k): v += int(bits[j * k + q]) << q
                    v2 = v ^ (1 << t)
                    if v < M:
                        ch_j[nch] = j; ch_m[nch] = v; ch_d[nch] = -1.0; nch += 1
                    if v2 < M:
                        ch_j[nch] = j; ch_m[nch] = v2; ch_d[nch] = 1.0; nch += 1
                    own = (1.0 if v2 >= M else 0.0) - (1.0 if v >= M else 0.0)
                dE = Apen * own
                for q in range(nch):
                    jj = ch_j[q]; mm = ch_m[q]; dd = ch_d[q]
                    dE += dd * c[jj, mm] + P(load[mm] + dd * w[jj], cap[mm], l1, l2) - P(load[mm], cap[mm], l1, l2)
                if dE <= 0.0 or np.random.random() < math.exp(-beta * dE):
                    bits[i] = 1.0 - bits[i]
                    for q in range(nch):
                        X[ch_j[q], ch_m[q]] += ch_d[q]; load[ch_m[q]] += ch_d[q] * w[ch_j[q]]; row[ch_j[q]] += ch_d[q]
        ok = True
        for j in range(J):
            if row[j] != 1.0: ok = False
            for m in range(M):
                if X[j, m] != 0.0 and X[j, m] != 1.0: ok = False
        if enc == BINARY:
            for j in range(J):
                v = 0
                for q in range(k): v += int(bits[j * k + q]) << q
                if v >= M: ok = False
        for m in range(M):
            if load[m] > cap[m] + 1e-9: ok = False
        out_ok[r] = ok; out_c[r] = (X * c).sum()
    return out_ok, out_c

@nb.njit(cache=True)
def sa_native(c, w, cap, l1, l2, J, M, R, sweeps, b0, b1, hard, seed):
    np.random.seed(seed)
    out_ok = np.zeros(R, np.bool_); out_c = np.zeros(R); load = np.zeros(M)
    for r in range(R):
        a = np.zeros(J, np.int64); load[:] = 0.0
        if hard:  # feasible start: largest tasks first, to the cheapest machine with room
            order = np.argsort(-w + np.random.random(J) * 0.5)
            for j in order:
                best = -1; bc = 1e18
                for m in range(M):
                    if load[m] + w[j] <= cap[m] and c[j, m] < bc: bc = c[j, m]; best = m
                if best < 0: best = np.argmin(load)
                a[j] = best; load[best] += w[j]
        else:
            for j in range(J):
                a[j] = np.random.randint(M); load[a[j]] += w[j]
        for s in range(sweeps):
            beta = b0 * (b1 / b0) ** (s / max(sweeps - 1, 1))
            for j in range(J):
                for _ in range(M - 1):  # same number of attempts per sweep as one-hot bits (approx.)
                    m2 = np.random.randint(M - 1); m1 = a[j]
                    if m2 >= m1: m2 += 1
                    if hard and load[m2] + w[j] > cap[m2] and load[m1] <= cap[m1]: continue
                    dE = c[j, m2] - c[j, m1]
                    if not hard:
                        dE += P(load[m1] - w[j], cap[m1], l1, l2) - P(load[m1], cap[m1], l1, l2)
                        dE += P(load[m2] + w[j], cap[m2], l1, l2) - P(load[m2], cap[m2], l1, l2)
                    if dE <= 0.0 or np.random.random() < math.exp(-beta * dE):
                        a[j] = m2; load[m1] -= w[j]; load[m2] += w[j]
        ok = True
        for m in range(M):
            if load[m] > cap[m] + 1e-9: ok = False
        tot = 0.0
        for j in range(J): tot += c[j, a[j]]
        out_ok[r] = ok; out_c[r] = tot
    return out_ok, out_c

def solve(enc, I, R, sweeps, seed, A=0.5, k=0.3, wdw=3.0):
    c, Apen, l1, l2 = params(I, A, k); J, M = I['J'], I['M']; w = I['w'].astype(float); cap = I['cap'].astype(float)
    rng = np.random.default_rng(seed)
    # hot: 95th percentile of |energy change| when reassigning a random task from a random state
    ds = []
    for _ in range(300):
        a = rng.integers(M, size=J); load = np.bincount(a, weights=w, minlength=M); j = rng.integers(J); m2 = rng.integers(M)
        m1 = a[j]; d = c[j, m2] - c[j, m1] + P(load[m1] - w[j], cap[m1], l1, l2) - P(load[m1], cap[m1], l1, l2) \
            + P(load[m2] + w[j], cap[m2], l1, l2) - P(load[m2], cap[m2], l1, l2)
        if m1 != m2: ds.append(abs(d))
    b0 = math.log(2) / max(np.percentile(ds, 95), Apen); b1 = math.log(100) / 1.0
    if enc in ('native', 'hard'):
        ok, cc = sa_native(c, w, cap, l1, l2, J, M, R, sweeps, b0, b1, enc == 'hard', seed)
    else:
        e = {'onehot': ONEHOT, 'dw': DW, 'binary': BINARY}[enc]
        ok, cc = sa_bits(e, c, w, cap, Apen, l1, l2, J, M, R, sweeps, b0, b1, wdw, seed)
    shift = float(I['cost'].min(1).sum())
    return ok, cc + shift

SIZES = {'20x5': (20, 5, 10), '30x6': (30, 6, 10), '50x8': (50, 8, 10), '100x10': (100, 10, 5)}
ENCS = ('onehot', 'dw', 'binary', 'native', 'hard')

def insts(key):
    J, M, NI = SIZES[key]; rng = np.random.default_rng(7000 + J * 13 + M)
    return [gen(rng, J, M) for _ in range(NI)]

def run(a):
    key, s, enc, R, sw, tag = a
    I = insts(key)[s]; t = time.time()
    ok, cc = solve(enc, I, R, sw, s * 11 + 3 + (99 if tag == 'pilot' else 0))
    return dict(size=key, seed=s, enc=enc, tag=tag, feas=float(ok.mean()), costs=[float(x) for x in cc[ok]], secs=time.time() - t)

if __name__ == '__main__':
    keys = sys.argv[1].split(',')
    opts = {}
    for key in keys:
        for s, I in enumerate(insts(key)):
            t = time.time(); opts[f'{key}_{s}'] = opt(I); print('opt', key, s, opts[f'{key}_{s}'], round(time.time() - t, 1), flush=True)
    jobs = [(key, s, enc, R, sw, tag) for key in keys for s in range(SIZES[key][2]) for enc in ENCS
            for tag, R, sw in (('full', 100, 1000), ('pilot', 20, 100))]
    solve('onehot', insts(keys[0])[0], 2, 2, 0)
    with Pool(4) as pool: res = pool.map(run, jobs)
    json.dump(dict(res=res, opts=opts), open('results/gap_results.json', 'w'))
    print('done', len(res))
