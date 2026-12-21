"""Revised weight rule (post hoc, because the frozen estimate A_hat=(f1-f0)/g0 gave lam~1-2, far below the threshold):
  'escalation': pilots of 1000 moves with lam = 1, 3, 9, ... until the pilot ends feasible; lam = 3 x that value.
Validated on 20 NEW instances generated with the same structure (20 customers, 4 vehicles, capacity = total demand / 4),
with no known optimum: feasibility and gap to the best solution found by any method are measured."""
import sys, json, time, numpy as np
sys.path.insert(0, 'results/qoblib')
import cvrp as C, validate_cvrp as V

def gen(seed, n=20, K=4):
    g = np.random.default_rng(700000 + seed); P = g.integers(0, 100, (n + 1, 2)).astype(float)
    D = np.rint(np.linalg.norm(P[:, None] - P[None], axis=2)).astype(np.int64)
    dem = np.concatenate([[0], g.integers(1, 100, n)]).astype(np.int64); cap = int(np.ceil(dem.sum() / K))
    return D, dem, cap

def lam_escalation(mode, D, dem, cap, dm):
    lam = 1.0
    for _ in range(10):
        d, ov = V.pilot(mode, 20, 4, D, dem, cap, lam, 1000, 0.3 * dm, 0.005 * dm, 97)
        if ov == 0: return 3 * lam
        lam *= 3
    return lam

out = []; t0 = time.time()
for s in range(20):
    D, dem, cap = gen(s); dm = D[D > 0].mean(); row = dict(seed=s, cap=cap); finals = {}
    for mode, lab in ((1, 'decod'), (0, 'perm_pen')):
        lr = lam_escalation(mode, D, dem, cap, dm); row[f'{lab}_lam_rule'] = lr
        for lam in (30, 100, 300, 1000, 'rule'):
            L = lr if lam == 'rule' else float(lam)
            r = np.array([C.sa(mode, 20, 4, D, dem, cap, L, 20000, 0.3 * dm, 0.005 * dm, k) for k in range(10)])
            finals[f'{lab}_{lam}'] = r[:, 0]
    best = min(v[v >= 0].min() for v in finals.values() if (v >= 0).any())
    for k, v in finals.items():
        ok = v >= 0; row[k] = dict(feas=float(ok.mean()), gap_med=float(np.median(100 * (v[ok] - best) / best)) if ok.any() else None)
    out.append(row)
    print(s, 'lam rule', row['decod_lam_rule'], row['perm_pen_lam_rule'], ' '.join(f"{k}:{row[k]['feas']:.1f}" for k in finals), f'{time.time()-t0:.0f}s', flush=True)
    json.dump(out, open('results/qoblib/validate_cvrp2.json', 'w'), indent=1)
