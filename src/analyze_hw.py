"""Compares P(opt) and P(feasible) on ibm_fez with the ideal and noisy simulations, and with uniform random sampling."""
import json
d = 'results/ibm_hw'
M = json.load(open(f'{d}/meta.json')); H = json.load(open(f'{d}/hw_counts.json'))
rows = []
for name, m in sorted(M.items()):
    c = H['counts'][name]; tot = sum(c.values()); f = m['feasible']; opt = m['opt']
    po = sum(v for k, v in c.items() if str(int(k, 2)) in f and abs(f[str(int(k, 2))] - opt) < 1e-9) / tot
    pf = sum(v for k, v in c.items() if str(int(k, 2)) in f) / tot
    nopt = sum(1 for v in f.values() if abs(v - opt) < 1e-9); N = 2 ** m['n']
    best = min((f[str(int(k, 2))] for k in c if str(int(k, 2)) in f), default=None)
    rows.append(dict(name=name, n=m['n'], twoq=H['twoq'][name], ideal=m['ideal_p_opt'], noisy=m['noisy_sim_p_opt'],
                     hw=po, hw_feas=pf, sim_feas=m['noisy_sim_p_feas'], rand_opt=nopt / N, rand_feas=len(f) / N,
                     best_found_is_opt=best is not None and abs(best - opt) < 1e-9))
json.dump(rows, open(f'{d}/hw_summary.json', 'w'), indent=1)
print(f"{'circuit':18s} n  2q   ideal  noisy   HW    rand | feasHW feasSim feasRand  opt.found")
for r in rows:
    print(f"{r['name']:18s}{r['n']:2d} {r['twoq']:4d} {r['ideal']:.4f} {r['noisy']:.4f} {r['hw']:.4f} {r['rand_opt']:.4f} | {r['hw_feas']:.3f} {r['sim_feas']:.3f} {r['rand_feas']:.3f}  {r['best_found_is_opt']}")
