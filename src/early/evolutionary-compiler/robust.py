import json, numpy as np, programs as P
from core import gen, opt, evaluate
R = json.load(open('results_gen4.json'))
names = ['B1_slack', 'B2_unbal', 'G1_shift', 'G2_centred', 'G4_centred_r']
out = {n: {} for n in names}
for J, M in [(20, 5), (30, 6), (40, 8)]:
    for seed in (11, 12, 13):
        rng = np.random.default_rng(seed*100 + J)
        T = [gen(rng, J, M) for _ in range(10)]; O = [opt(I) for I in T]
        for n in names:
            f = getattr(P, n); c = R[n]['consts']
            r = evaluate(lambda I: f(I, *c), T, O, reads=100, seed0=seed*1000)
            out[n].setdefault(f'{J}x{M}', []).append(r)
for n in names:
    print(n, ' | '.join(f"{k}: gap {np.mean([r['gap'] for r in v]):.1f}±{np.std([r['gap'] for r in v]):.1f} opt {sum(r['nopt'] for r in v)}/30 feas {np.mean([r['feas'] for r in v]):.0f}% infeas {sum(r['nofeas'] for r in v)}" for k, v in out[n].items()))
json.dump(out, open('results_robust.json', 'w'), indent=1, default=float)
