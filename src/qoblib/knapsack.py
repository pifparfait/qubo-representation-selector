"""Validation of rule v2 (weight by escalation) on a new family: 0-1 knapsack, strongly
correlated instances (Pisinger): w in [1,1000], v = w + 100, C = 0.5 sum w. Exact optimum by dynamic programming.
  qubo_slack : E = -sum v x + A (sum w x + sum 2^k s_k - C)^2, single-bit SA (standard QUBO with binary slack)
               A by rule v2 (pilots x3 until feasible, A = 3x) versus a fixed grid
  native     : SA over feasible solutions only (add if it fits, remove, swap)"""
import sys, json, time, numpy as np
from numba import njit

def gen(seed, n):
    g = np.random.default_rng(800000 + seed); w = g.integers(1, 1001, n); v = w + 100; C = int(w.sum() // 2)
    return w.astype(np.int64), v.astype(np.int64), C

def dp(w, v, C):
    best = np.zeros(C + 1, np.int64)
    for wi, vi in zip(w, v): best[wi:] = np.maximum(best[wi:], best[:-wi] + vi) if wi <= C else best[wi:]
    return int(best[C])

@njit(cache=True)
def sa_slack(w, v, C, A, steps, T0, T1, seed):
    np.random.seed(seed); n = len(w); kb = 0
    while (1 << kb) <= C: kb += 1
    coef = np.concatenate((w, np.array([1 << k for k in range(kb)], np.int64))); N = n + kb
    x = np.zeros(N, np.int64); r = -C; E = A * r * r
    for t in range(steps):
        T = T0 * (T1 / T0) ** (t / steps); i = np.random.randint(N); a = coef[i]
        dr = -a if x[i] == 1 else a
        dv = 0.0
        if i < n: dv = v[i] if x[i] == 1 else -v[i]
        d = dv + A * ((r + dr) * (r + dr) - r * r)
        if d <= 0 or np.random.random() < np.exp(-d / T):
            x[i] ^= 1; r += dr; E += d
    load = 0; val = 0
    for i in range(n):
        if x[i] == 1: load += w[i]; val += v[i]
    return val if load <= C else -1

@njit(cache=True)
def sa_native(w, v, C, steps, T0, T1, seed):
    np.random.seed(seed); n = len(w); x = np.zeros(n, np.int64); load = 0; val = 0
    for t in range(steps):
        T = T0 * (T1 / T0) ** (t / steps); i = np.random.randint(n)
        if x[i] == 1:
            if np.random.random() < np.exp(-v[i] / T): x[i] = 0; load -= w[i]; val -= v[i]
        elif load + w[i] <= C: x[i] = 1; load += w[i]; val += v[i]
        else:  # swap with a random item inside
            j = np.random.randint(n)
            if x[j] == 1 and load - w[j] + w[i] <= C:
                d = v[j] - v[i]
                if d <= 0 or np.random.random() < np.exp(-d / T): x[j] = 0; x[i] = 1; load += w[i] - w[j]; val += v[i] - v[j]
    return val

def a_rule(w, v, C, steps, T0, T1):
    A = 1e-6
    for _ in range(20):
        if sa_slack(w, v, C, A, steps // 20, T0, T1, 97) >= 0: return 3 * A
        A *= 3
    return A

if __name__ == '__main__':
    out = []; t0 = time.time()
    for n in (30, 60, 100):
        for s in range(10):
            w, v, C = gen(s, n); opt = dp(w, v, C); steps = 2000 * n; T0, T1 = 300.0, 1.0
            row = dict(n=n, seed=s, opt=opt); Ar = a_rule(w, v, C, steps, T0, T1); row['A_rule'] = Ar
            cfg = {f'qubo_A{A:g}': A for A in (1e-4, 1e-3, 1e-2, 1e-1, 1.0)}; cfg['qubo_rule'] = Ar
            for k, A in cfg.items():
                r = np.array([sa_slack(w, v, C, A, steps, T0, T1, q) for q in range(20)]); ok = r >= 0
                row[k] = dict(feas=float(ok.mean()), hit=float((r == opt).mean()), gap_med=float(np.median(100 * (opt - r[ok]) / opt)) if ok.any() else None)
            r = np.array([sa_native(w, v, C, steps, T0, T1, q) for q in range(20)])
            row['native'] = dict(feas=1.0, hit=float((r == opt).mean()), gap_med=float(np.median(100 * (opt - r) / opt)))
            out.append(row)
            print(n, s, 'A_rule %.2g' % Ar, ' '.join(f"{k}:f{row[k]['feas']:.2f},h{row[k]['hit']:.2f},g{row[k]['gap_med'] if row[k]['gap_med'] is None else round(row[k]['gap_med'],2)}" for k in list(cfg) + ['native']), f'{time.time()-t0:.0f}s', flush=True)
            json.dump(out, open('results/qoblib/knapsack_results.json', 'w'), indent=1)
