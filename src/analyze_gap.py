import json, math, numpy as np
from collections import defaultdict
d = json.load(open('results/gap_results.json'))
res, opts = d['res'], d['opts']
full = defaultdict(dict); pilot = defaultdict(dict)
for r in res: (full if r['tag'] == 'full' else pilot)[(r['size'], r['seed'])][r['enc']] = r
def met(r):
    o = opts[f"{r['size']}_{r['seed']}"][0]; R = 100 if r['tag'] == 'full' else 20; c = np.array(r['costs'])
    gaps = 100 * (c - o) / o if len(c) else np.array([])
    return dict(feas=len(c) / R, p=float((c <= o + 1e-9).mean() * len(c) / R) if len(c) else 0.0,
                best=float(gaps.min()) if len(c) else None,
                pen=float(np.concatenate([gaps, np.full(R - len(c), 100.0)]).mean()))
qb = lambda e, J, M: {'onehot': J*M, 'dw': J*(M-1), 'binary': J*math.ceil(math.log2(M)), 'native': J*M, 'hard': J*M}[e]
HW = {'quadratic_annealer': ['onehot', 'dw'], 'qaoa_hubo_xy': ['onehot', 'dw', 'binary', 'native'], 'constrained_hybrid': ['onehot', 'dw', 'binary', 'native', 'hard']}
out = {}
for size in ['20x5', '30x6', '50x8', '100x10']:
    J, M = map(int, size.split('x')); seeds = sorted(s for k, s in full if k == size)
    per = {}
    for e in ['onehot', 'dw', 'binary', 'native', 'hard']:
        ms = [met(full[(size, s)][e]) for s in seeds]
        per[e] = dict(qubits=qb(e, J, M) + (0 if e != 'onehot' else 0), solved=sum(m['p'] > 0 for m in ms), p=float(np.mean([m['p'] for m in ms])),
                      feas=float(np.mean([m['feas'] for m in ms])), pen=float(np.mean([m['pen'] for m in ms])),
                      best=float(np.median([m['best'] if m['best'] is not None else 100 for m in ms])),
                      secs=float(np.mean([full[(size, s)][e]['secs'] for s in seeds])))
    sel = {}
    for hw, cands in HW.items():
        ms, picks = [], []
        for s in seeds:
            allc = [x for e in cands for x in pilot[(size, s)][e]['costs']]; worst = 2 * min(allc) if allc else 1e9
            sc = lambda e: (sum(pilot[(size, s)][e]['costs']) + worst * (20 - len(pilot[(size, s)][e]['costs']))) / 20
            e = min(cands, key=sc); picks.append(e); ms.append(met(full[(size, s)][e]))
        sel[hw] = dict(solved=sum(m['p'] > 0 for m in ms), p=float(np.mean([m['p'] for m in ms])), pen=float(np.mean([m['pen'] for m in ms])),
                       best=float(np.median([m['best'] if m['best'] is not None else 100 for m in ms])), picks=sorted(set(picks)))
    out[size] = dict(NI=len(seeds), per_enc=per, selector=sel)
    print(f'\n== GAP {size} ({len(seeds)} inst, MILP optimum)')
    for e, a in per.items():
        print(f"  {e:7s} q={a['qubits']:4d} solved={a['solved']}/{len(seeds)} p={a['p']*100:5.1f}% feas={a['feas']*100:5.1f}% pen={a['pen']:6.2f}% best_med={a['best']:5.2f}% t={a['secs']:.1f}s")
    for hw, a in sel.items():
        print(f"  SELECTOR[{hw}] solved={a['solved']} p={a['p']*100:.1f}% pen={a['pen']:.2f}% best_med={a['best']:.2f}% picks={a['picks']}")
json.dump(out, open('results/gap_summary.json', 'w'), indent=1)
