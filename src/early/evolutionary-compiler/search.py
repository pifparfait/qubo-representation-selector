import json, time, numpy as np, programs as P
from core import gen, opt, evaluate
rng = np.random.default_rng(2026)
train = [gen(rng, 8, 3) for _ in range(6)]; train2 = [gen(rng, 14, 4) for _ in range(4)]; train = train[:4] + train2; tro = [opt(I) for I in train]
tests = {f'{J}x{M}': [gen(rng, J, M) for _ in range(10)] for J, M in [(8, 3), (14, 4), (20, 5), (30, 6)]}
topt = {k: [opt(I) for I in v] for k, v in tests.items()}
out = {}
for name, grid in P.GRIDS.items():
    t = time.time(); f = getattr(P, name)
    best = min(grid, key=lambda c: evaluate(lambda I: f(I, *c), train, tro, reads=50)['score'])
    tr = evaluate(lambda I: f(I, *best), train, tro, reads=50)
    res = {'consts': best, 'train': tr}
    for k in tests: res[k] = evaluate(lambda I: f(I, *best), tests[k], topt[k], reads=100, seed0=1000)
    out[name] = res
    print(name, best, f'{time.time()-t:.0f}s', ' | '.join(f"{k}: opt {res[k]['nopt']}/10 gap {res[k]['gap']:.1f} feas {res[k]['feas']:.0f}% nv {res[k]['nvars']:.0f} rng {res[k]['rng']:.0f}" for k in tests), flush=True)
json.dump(out, open('results_gen4.json', 'w'), indent=1, default=float)
