import json, math, sys, numpy as np
from collections import defaultdict
d = json.load(open('results/tsp_big_8_10_12_15_20_30_50.json'))
res, opts = d['res'], d['opts']
ref = {}
for r in res:
    k = f"{r['n']}_{r['seed']}"
    b = min(r['lens']) if r['lens'] else math.inf
    ref[k] = min(ref.get(k, math.inf), b)
import elkai
sys.path.insert(0, 'results'); import tsp_big as B
LKH = {}
for k, o in opts.items():
    if o is not None: ref[k] = o
    else:
        n, s = map(int, k.split('_')); D = B.inst(n, s)
        t = elkai.DistanceMatrix(np.round(D * 1e6).astype(int).tolist()).solve_tsp(runs=10)
        LKH[k] = float(sum(D[t[i], t[i + 1]] for i in range(len(t) - 1)))
        print('ref', k, 'LKH', round(LKH[k], 4), 'best SA', round(ref[k], 4))
        ref[k] = min(ref[k], LKH[k])
def m_of(r):
    k = f"{r['n']}_{r['seed']}"; o = ref[k]; L = np.array(r['lens'])
    R = 100 if r['tag'] == 'full' else 20
    hits = int((L <= o * (1 + 1e-9)).sum()) if len(L) else 0
    gaps = 100 * (L - o) / o if len(L) else np.array([])
    pen = np.concatenate([gaps, np.full(R - len(L), 100.0)])  # infeasible = 100 %
    return dict(feas=len(L) / R, p=hits / R, best=float(gaps.min()) if len(L) else None, pen=float(pen.mean()))
full = defaultdict(dict); pilot = defaultdict(dict)
for r in res:
    (full if r['tag'] == 'full' else pilot)[(r['n'], r['seed'])][(r['enc'], r['A'])] = (r, m_of(r))
sizes = sorted({n for n, s in full})
qub = lambda enc, n: {'onehot': (n-1)**2, 'dw': (n-1)*(n-2), 'binary': (n-1)*math.ceil(math.log2(n-1)), 'native': (n-1)**2}[enc]
HW = {'quadratic_annealer': ['onehot', 'dw'], 'qaoa_hubo_xy': ['onehot', 'dw', 'binary', 'native'], 'few_qubits(<=1.2*m*log2m)': ['binary']}
out = {}
for n in sizes:
    seeds = sorted(s for nn, s in full if nn == n)
    confs = sorted({c for s in seeds for c in full[(n, s)]})
    agg = {}
    for c in confs:
        ms = [full[(n, s)][c][1] for s in seeds]
        agg[c] = dict(solved=sum(m['p'] > 0 for m in ms), p=float(np.mean([m['p'] for m in ms])),
                      feas=float(np.mean([m['feas'] for m in ms])), pen=float(np.mean([m['pen'] for m in ms])),
                      best=float(np.median([m['best'] if m['best'] is not None else 100 for m in ms])),
                      secs=float(np.mean([full[(n, s)][c][0]['secs'] for s in seeds])))
    best_per_enc = {}
    for enc in ('onehot', 'dw', 'binary', 'native'):
        cs = [c for c in confs if c[0] == enc]
        best_per_enc[enc] = min(cs, key=lambda c: (agg[c]['pen'], -agg[c]['p']))
    sel = {}
    for hw, cands in HW.items():
        picks, ms = [], []
        for s in seeds:
            cc = [c for c in pilot[(n, s)] if c[0] in cands]
            allL = [x for c2 in cc for x in pilot[(n, s)][c2][0]['lens']]
            worst = 2 * min(allL) if allL else 1e9
            def score(c):  # mean penalized length in the pilot pass (infeasible = 2x best pilot)
                L = pilot[(n, s)][c][0]['lens']; return (sum(L) + worst * (20 - len(L))) / 20
            c = min(cc, key=score); picks.append(f'{c[0]}@{c[1]}'); ms.append(full[(n, s)][c][1])
        sel[hw] = dict(solved=sum(m['p'] > 0 for m in ms), p=float(np.mean([m['p'] for m in ms])),
                       pen=float(np.mean([m['pen'] for m in ms])), best=float(np.median([m['best'] if m['best'] is not None else 100 for m in ms])),
                       picks=picks)
    out[n] = dict(NI=len(seeds), exact=n <= 20,
                  per_enc={enc: dict(conf=list(c), qubits=qub(enc, n), **agg[c]) for enc, c in best_per_enc.items()},
                  onehot_default=agg[('onehot', 1.0)], selector=sel)
json.dump(out, open('results/tsp_big_summary.json', 'w'), indent=1)
for n, o in out.items():
    print(f"\n== n={n} ({o['NI']} inst, {'exact optimum' if o['exact'] else 'ref=best found'})")
    for enc, a in o['per_enc'].items():
        print(f"  {enc:7s} A={a['conf'][1]} q={a['qubits']:4d} solved={a['solved']}/{o['NI']} p={a['p']*100:5.1f}% feas={a['feas']*100:5.1f}% gap_pen={a['pen']:6.2f}% best_med={a['best']:5.2f}% t={a['secs']:.1f}s")
    a = o['onehot_default']; print(f"  onehot A=1.0 (default) solved={a['solved']} p={a['p']*100:.1f}% pen={a['pen']:.2f}%")
    for hw, a in o['selector'].items():
        print(f"  SELECTOR[{hw}] solved={a['solved']} p={a['p']*100:.1f}% pen={a['pen']:.2f}% best_med={a['best']:.2f}%  picks={sorted(set(a['picks']))}")
