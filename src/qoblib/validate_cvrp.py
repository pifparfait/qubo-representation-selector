"""Out-of-sample validation of the rule's weight (RULE.md, step 3) on routing: instances 28-55 (not used to
choose weights). Rule weight: pilots of 1000 moves with lam=0 (f0, g0) and lam=1e4 (f1): lam = 2 (f1-f0)/g0.
Compared with fixed weights {30, 100, 300, 1000, 3000}, for the decoder and the penalized permutation."""
import sys, glob, json, time, numpy as np
from numba import njit
sys.path.insert(0, 'results/qoblib')
import cvrp as C

@njit(cache=True)
def pilot(mode, n, K, D, dem, cap, lam, steps, T0, T1, seed):
    np.random.seed(seed); m = n + K - 1 if mode == 0 else n; seq = np.random.permutation(m).astype(np.int64)
    if mode == 0: cur, ov = C.cost_pen(seq, n, D, dem, cap, lam)
    else: cur, ov = C.cost_split(seq, D, dem, cap, K, lam)
    for t in range(steps):
        T = T0 * (T1 / T0) ** (t / steps); i = np.random.randint(m); j = np.random.randint(m)
        if i == j: continue
        if i > j: i, j = j, i
        seq[i:j + 1] = seq[i:j + 1][::-1].copy()
        if mode == 0: new, nov = C.cost_pen(seq, n, D, dem, cap, lam)
        else: new, nov = C.cost_split(seq, D, dem, cap, K, lam)
        if new - cur <= 0 or np.random.random() < np.exp(-(new - cur) / T): cur = new; ov = nov
        else: seq[i:j + 1] = seq[i:j + 1][::-1].copy()
    return cur - lam * ov, ov  # distance, exceso

if __name__ == '__main__':
    files = sorted(glob.glob(f'{C.Q}/XSH-*.vrp'))[27:]; R = 10; ST = 20000; K = 4; n = 20; out = []; t0 = time.time()
    for f in files:
        D, dem, cap, opt = C.load(f); dm = D[D > 0].mean(); row = dict(name=f.split('/')[-1][:-4], opt=opt)
        for mode, lab in ((1, 'decod'), (0, 'perm_pen')):
            f0, g0 = pilot(mode, n, K, D, dem, cap, 0.0, 1000, 0.3 * dm, 0.005 * dm, 99)
            f1, g1 = pilot(mode, n, K, D, dem, cap, 1e4, 1000, 0.3 * dm, 0.005 * dm, 98)
            lam_rule = 2 * max(f1 - f0, 1.0) / max(g0, 1.0)
            for lam in (30, 100, 300, 1000, 3000, 'rule'):
                L = lam_rule if lam == 'rule' else float(lam)
                r = np.array([C.sa(mode, n, K, D, dem, cap, L, ST, 0.3 * dm, 0.005 * dm, s) for s in range(R)])
                fin = r[:, 0]; ok = fin >= 0
                row[f'{lab}_{lam}'] = dict(lam=L, feas=float(ok.mean()), hit=float((fin == opt).mean()),
                                         gap_med=float(np.median(100 * (fin[ok] - opt) / opt)) if ok.any() else None)
        out.append(row)
        print(row['name'], 'rule', round(row['decod_rule']['lam']), round(row['perm_pen_rule']['lam']), ' '.join(f"{k}:{v['feas']:.1f}" for k, v in row.items() if isinstance(v, dict)), f'{time.time()-t0:.0f}s', flush=True)
        json.dump(out, open('results/qoblib/validate_cvrp.json', 'w'), indent=1)
