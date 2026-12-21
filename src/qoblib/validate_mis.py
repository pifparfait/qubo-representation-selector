"""Out-of-sample validation of the rule (RULE.md) on 13 QOBLIB 07 graphs not used before.
Options: QUBO with A in {1.05, 1.2 (rule), 2, 4} and native. 30 reads, 200 sweeps."""
import sys, json, numpy as np
sys.path.insert(0, 'results/qoblib')
import mis as M
names = ['aves-sparrow-social', 'farm', 'football', 'ibm32', 'insecta-ant-colony1-day38', 'insecta-ant-colony3-day09',
         'mammalia-kangaroo-interactions', 'sloane_1zc_128', 'es60fst01', 'es60fst02', 'es60fst03', 'es60fst04', 'sorrell4']
R, SW = 30, 200; out = []
for nm in names:
    n, m, ptr, adj, opt = M.load(nm); steps = SW * n; row = dict(name=nm, n=n, m=m, opt=opt)
    opts = {f'qubo_A{A}': (lambda s, A=A: M.sa_qubo(n, ptr, adj, A, steps, 2.0, 0.05, s)) for A in (1.05, 1.2, 2.0, 4.0)}
    opts['native'] = lambda s: M.sa_native(n, ptr, adj, steps, 2.0, 0.05, s)
    for k, f in opts.items():
        r = np.array([f(s) for s in range(R)]); row[k] = dict(hit=float((r == opt).mean()), feas=float((r >= 0).mean()), best=int(r.max()))
    out.append(row); print(nm, n, opt, ' '.join(f"{k}:{row[k]['hit']:.2f}/{row[k]['feas']:.2f}" for k in opts), flush=True)
json.dump(out, open('results/qoblib/validate_mis.json', 'w'), indent=1)
