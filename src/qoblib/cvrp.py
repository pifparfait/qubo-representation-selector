"""QOBLIB 09 (capacitated vehicle routing, 55 XSH-n20-k4 instances, known optimum).
Three representations, same search (SA with 2-opt reversals on a sequence):
  perm_pen : sequence of 20 customers + 3 separators (routes = segments); capacity penalized lam * excess
  decod    : 'giant tour' of 20 customers + optimal split into <=4 routes (dynamic programming), with the capacity
             excess penalized. Removes the route constraint (like the surjective codes of 2612.19771),
             but NOT the capacity: in these instances total capacity equals total demand exactly (tight bin
             packing), so a penalty-free decoding is almost never feasible.
  one-hot QUBO: not run; only its qubits are counted (see TSP n=20: 0/10 even without capacity)."""
import sys, glob, json, time, numpy as np
from numba import njit
Q = 'external/QOBLIB/09-routing/instances'

def load(f):
    L = open(f).read().split('\n'); xy = {}; dem = {}; sec = None; cap = None; opt = None
    for l in L:
        s = l.split()
        if l.startswith('CAPACITY'): cap = int(s[-1])
        if 'Optimal cost' in l: opt = int(l.split(':')[-1].strip(' "'))
        if l.startswith(('NODE_COORD', 'DEMAND', 'DEPOT')): sec = l.split('_')[0]; continue
        if sec == 'NODE' and len(s) == 3: xy[int(s[0])] = (float(s[1]), float(s[2]))
        if sec == 'DEMAND' and len(s) == 2: dem[int(s[0])] = int(s[1])
    ids = sorted(xy); P = np.array([xy[i] for i in ids]); D = np.rint(np.linalg.norm(P[:, None] - P[None], axis=2)).astype(np.int64)
    return D, np.array([dem[i] for i in ids], np.int64), cap, opt

@njit(cache=True)
def cost_pen(seq, n, D, dem, cap, lam):
    tot = 0; over = 0; prev = 0; load = 0
    for it in seq:
        if it >= n:  # separator: return to the depot
            tot += D[prev, 0]; prev = 0
            if load > cap: over += load - cap
            load = 0
        else:
            c = it + 1; tot += D[prev, c]; prev = c; load += dem[c]
    tot += D[prev, 0]
    if load > cap: over += load - cap
    return tot + lam * over, over

@njit(cache=True)
def cost_split(seq, D, dem, cap, K, lam):
    """Optimal split of the giant tour into <=K routes minimizing distance + lam*excess (DP O(K n^2))."""
    n = len(seq); INF = 1e18; f = np.full((K + 1, n + 1), INF); g = np.zeros((K + 1, n + 1)); f[0, 0] = 0.0
    for r in range(1, K + 1):
        for i in range(n):
            if f[r - 1, i] >= INF: continue
            load = 0; c = 0.0; prev = 0
            for j in range(i, n):
                v = seq[j] + 1; load += dem[v]; c += D[prev, v]; prev = v
                ov = load - cap if load > cap else 0
                val = f[r - 1, i] + c + D[prev, 0] + lam * ov
                if val < f[r, j + 1]: f[r, j + 1] = val; g[r, j + 1] = g[r - 1, i] + ov
    best = INF; bo = 0.0
    for r in range(K + 1):
        if f[r, n] < best: best = f[r, n]; bo = g[r, n]
    return best, bo

@njit(cache=True)
def sa(mode, n, K, D, dem, cap, lam, steps, T0, T1, seed):
    np.random.seed(seed); m = n + K - 1 if mode == 0 else n
    seq = np.random.permutation(m).astype(np.int64)
    if mode == 0: cur, ov = cost_pen(seq, n, D, dem, cap, lam)
    else: cur, ov = cost_split(seq, D, dem, cap, K, lam)
    bestc = 10 ** 12
    for t in range(steps):
        T = T0 * (T1 / T0) ** (t / steps)
        i = np.random.randint(m); j = np.random.randint(m)
        if i == j: continue
        if i > j: i, j = j, i
        seq[i:j + 1] = seq[i:j + 1][::-1].copy()
        if mode == 0: new, nov = cost_pen(seq, n, D, dem, cap, lam)
        else: new, nov = cost_split(seq, D, dem, cap, K, lam)
        d = new - cur
        if d <= 0 or np.random.random() < np.exp(-d / T):
            cur = new; ov = nov
            if ov == 0:
                real = cur if mode == 1 else cur  # with ov=0 the penalty is 0
                if real < bestc: bestc = real
        else:
            seq[i:j + 1] = seq[i:j + 1][::-1].copy()
    # final read (like an annealer: the last configuration) and best feasible seen
    return (cur if ov == 0 else -1), (bestc if bestc < 10 ** 12 else -1)

if __name__ == '__main__':
    files = sorted(glob.glob(f'{Q}/XSH-*.vrp')); R = int(sys.argv[1]); ST = int(sys.argv[2]); K = 4; n = 20
    configs = [('perm_pen_lam30', 0, 30), ('perm_pen_lam300', 0, 300), ('perm_pen_lam300_x10', 0, 300), ('decod_lam30', 1, 30), ('decod_lam300', 1, 300)]
    out = []; t0 = time.time()
    for f in files:
        D, dem, cap, opt = load(f); dm = D[D > 0].mean(); row = dict(name=f.split('/')[-1][:-4], opt=opt, cap=cap, load_ratio=float(dem.sum() / (K * cap)))
        for lab, mode, lam in configs:
            st = ST * 10 if lab.endswith('x10') else ST
            r = np.array([sa(mode, n, K, D, dem, cap, float(lam), st, 0.3 * dm, 0.005 * dm, s) for s in range(R)])
            fin = r[:, 0]; ok = fin >= 0
            gaps = 100 * (fin[ok] - opt) / opt
            row[lab] = dict(feas=float(ok.mean()), hit=float((fin == opt).mean()), gap_med=float(np.median(gaps)) if ok.any() else None,
                            best_gap=float(100 * (r[:, 1][r[:, 1] >= 0].min() - opt) / opt) if (r[:, 1] >= 0).any() else None)
        out.append(row)
        print(row['name'], 'opt', opt, ' '.join(f"{k}: f{row[k]['feas']:.2f} h{row[k]['hit']:.2f} g{row[k]['gap_med']}" for k, _, _ in configs), f'{time.time()-t0:.0f}s', flush=True)
    json.dump(out, open('results/qoblib/cvrp_results.json', 'w'), indent=1)
