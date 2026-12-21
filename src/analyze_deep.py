"""Analysis of the deep tests (TSP or GAP). Weights tuned on instances 0-9, results on 10-19.
Metrics: solved to optimality, P(optimum) per read with 95 % bootstrap CI, feasibility, median gap of the best,
mean penalized gap (infeasible = 100 %), time and median TTS99 (s). Pilot-based selector and learned rule."""
import sys, json, math, numpy as np
from collections import defaultdict
fam = sys.argv[1]
d = json.load(open(f'results/deep_{fam}_results.json')); res, opts = d['res'], d['opts']
SZ = 'n' if fam == 'tsp' else 'size'; VAL = 'lens' if fam == 'tsp' else 'costs'
TRAIN, TEST = range(10), range(10, 20)
def cfg(r): return (r['meth'], r['enc'], r['sweeps'], r['A'], r.get('k', 0))
runs = defaultdict(dict)   # (size, seed) -> cfg -> run
pil = defaultdict(dict)
for r in res: (pil if r['tag'] == 'pilot' else runs)[(r[SZ], r['seed'])][cfg(r)] = r
def met(r, size, s):
    o = opts[f'{size}_{s}']; o = o[0] if isinstance(o, list) else o
    v = np.array(r[VAL]); R = r['R']; gaps = 100 * (v - o) / o if len(v) else np.array([])
    p = float((v <= o * (1 + 1e-9) + 1e-9).sum() / R) if len(v) else 0.0
    tts = 0.0 if p >= 1 else (math.inf if p == 0 else (r['secs'] / R) * math.log(0.01) / math.log(1 - p))
    return dict(p=p, feas=len(v) / R, best=float(gaps.min()) if len(v) else 100.0,
                pen=float(np.concatenate([gaps, np.full(R - len(v), 100.0)]).mean()), secs=r['secs'], tts=tts)
def boot(x, B=2000):
    x = np.asarray(x); rng = np.random.default_rng(0); bs = rng.choice(x, (B, len(x))).mean(1)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
def agg(ms):
    p = [m['p'] for m in ms]
    return dict(solved=sum(x > 0 for x in p), N=len(ms), p=float(np.mean(p)), p_ci=boot(p), feas=float(np.mean([m['feas'] for m in ms])),
                best_med=float(np.median([m['best'] for m in ms])), pen=float(np.mean([m['pen'] for m in ms])),
                secs=float(np.mean([m['secs'] for m in ms])), tts_med=float(np.median([m['tts'] for m in ms])))
sizes = sorted({k[0] for k in runs}, key=lambda x: (len(str(x)), str(x)))
FAMS = {'native': ('sa', 'native', 1000), 'hard capacity': ('sa', 'hard', 1000),
        'one-hot': ('sa', 'onehot', 1000), 'one-hot 10x sweeps': ('sa', 'onehot', 10000),
        'one-hot neal': ('neal', 'onehot', 1000), 'one-hot neal 10x': ('neal', 'onehot', 10000),
        'domain-wall': ('sa', 'dw', 1000), 'binary (HUBO)': ('sa', 'binary', 1000)}
HW = {'quadratic annealer': ['one-hot', 'domain-wall'], 'QAOA with HUBO and XY': ['one-hot', 'domain-wall', 'binary (HUBO)', 'native'],
      'constrained hybrid': ['one-hot', 'domain-wall', 'binary (HUBO)', 'native', 'hard capacity']}
if fam == 'tsp': HW.pop('constrained hybrid')
out = {}
for size in sizes:
    o = {}; tuned = {}
    for name, (meth, enc, sw) in FAMS.items():
        cs = sorted({c for s in TRAIN if (size, s) in runs for c in runs[(size, s)] if c[:3] == (meth, enc, sw)})
        if not cs: continue
        c = min(cs, key=lambda c: np.mean([met(runs[(size, s)][c], size, s)['pen'] for s in TRAIN]))
        tuned[name] = c
        o[name] = dict(conf=dict(A=c[3], k=c[4]), **agg([met(runs[(size, s)][c], size, s) for s in TEST]))
    sel = {}
    for hw, cands in HW.items():
        cands = [x for x in cands if x in tuned]
        # (a) pilot-based selector: every configuration in the grid of the admissible families
        ms, picks, over = [], defaultdict(int), []
        for s in TEST:
            cc = [c for c in pil[(size, s)] if any(c[:2] == FAMS[x][:2] for x in cands)]
            allv = [x for c in cc for x in pil[(size, s)][c][VAL]]; worst = 2 * min(allv) if allv else 1e9
            sc = lambda c: (sum(pil[(size, s)][c][VAL]) + worst * (20 - len(pil[(size, s)][c][VAL]))) / 20
            c = min(cc, key=sc); picks[c[1]] += 1
            full_c = (c[0], c[1], 1000, c[3], c[4])
            ms.append(met(runs[(size, s)][full_c], size, s)); over.append(sum(pil[(size, s)][x]['secs'] for x in cc))
        a = agg(ms); a['picks'] = dict(picks); a['overhead_s'] = float(np.mean(over)); sel[hw + ' · pilots'] = a
        # (b) rule learned on training data: the tuned family with the lowest penalized gap on 0-9
        best = min(cands, key=lambda x: np.mean([met(runs[(size, s)][tuned[x]], size, s)['pen'] for s in TRAIN]))
        sel[hw + ' · rule'] = dict(pick=best, **o[best])
    out[str(size)] = dict(families=o, selector=sel)
    print(f'\n== {fam.upper()} {size} (test: 10 new instances; weights tuned on another 10)')
    for name, a in o.items():
        print(f"  {name:22s} {a['conf']} solved={a['solved']}/{a['N']} P(opt)={100*a['p']:5.1f}% [{100*a['p_ci'][0]:.1f},{100*a['p_ci'][1]:.1f}] feas={100*a['feas']:5.1f}% gap_best={a['best_med']:6.2f}% pen={a['pen']:6.2f}% t={a['secs']:5.1f}s TTS99={a['tts_med']:.3g}s")
    for name, a in sel.items():
        extra = f"picks={a.get('picks', a.get('pick'))}" + (f" overhead={a['overhead_s']:.1f}s" if 'overhead_s' in a else '')
        print(f"  SEL {name:38s} solved={a['solved']}/{a['N']} P(opt)={100*a['p']:5.1f}% pen={a['pen']:6.2f}% gap_best={a['best_med']:.2f}% {extra}")
json.dump(out, open(f'results/deep_{fam}_summary.json', 'w'), indent=1)
