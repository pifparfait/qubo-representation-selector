import json, numpy as np
from collections import defaultdict
r = json.load(open('results/qaoa_sim_results.json'))
cn = json.load(open('results/qaoa_cnot2.json'))
g = defaultdict(list)
for x in r: g[(x['fam'], x['enc'], x['A'])].append(x)
NAME = {'onehot': 'one-hot + X', 'dw': 'domain-wall + X', 'binary': 'binary HUBO + X', 'xy': 'XY (one constraint in the mixer)',
        'perm': 'permutations (all in the mixer)', 'hard': 'capacity in the mixer (ideal)'}
CN = {('tsp', 'onehot'): 'TSP 5 onehot', ('tsp', 'dw'): 'TSP 5 dw', ('tsp', 'binary'): 'TSP 5 binary', ('tsp', 'xy'): 'TSP 5 native', ('tsp', 'perm'): 'TSP 5 perm',
      ('gap', 'onehot'): 'GAP 5x3 onehot', ('gap', 'dw'): 'GAP 5x3 dw', ('gap', 'binary'): 'GAP 5x3 binary', ('gap', 'xy'): 'GAP 5x3 native'}
out = {}
for fam in ('tsp', 'gap'):
    print(f'\n== {fam}')
    for enc in ('onehot', 'dw', 'binary', 'xy', 'perm', 'hard'):
        cands = [k for k in g if k[0] == fam and k[1] == enc]
        if not cands: continue
        # weight chosen by the best mean P(opt) at p=5 (favours the penalized encodings)
        k = max(cands, key=lambda k: np.mean([x['layers'][-1]['p_opt'] for x in g[k]]))
        xs = g[k]; P = len(xs[0]['layers'])
        popt = np.array([[x['layers'][p]['p_opt'] for p in range(P)] for x in xs])
        pfe = np.array([[x['layers'][p]['p_feas'] for p in range(P)] for x in xs])
        rnd = np.mean([x['rand_opt'] for x in xs]); c = cn.get(CN.get((fam, enc)), {})
        row = dict(A=k[2], N=len(xs), qubits=c.get('qubits', xs[0]['n']), cx=c.get('cx_routed'), p_opt=popt.mean(0).tolist(), p_opt_best=float(popt.max(1).mean()),
                   p_feas=pfe.mean(0).tolist(), random=float(rnd))
        out[f'{fam} {enc}'] = row
        print(f"  {NAME[enc]:40s} A={k[2]} qubits={row['qubits']} CNOT/layer={row['cx']} P(opt) p=1..{P}: {[round(100*v,1) for v in row['p_opt']]} | best p: {100*row['p_opt_best']:.1f}% | P(fact) p={P}: {100*row['p_feas'][-1]:.0f}% | random {100*rnd:.2f}%")
json.dump(out, open('results/qaoa_summary.json', 'w'), indent=1)
