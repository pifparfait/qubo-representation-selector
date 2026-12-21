"""Exports the circuits (p=1, angles optimized without noise) to QASM 2 in basis gates, plus the data needed to
decode them, to run on IBM hardware with ibm_run.py."""
import sys, json, os, numpy as np
from qiskit import transpile, qasm2
sys.path.insert(0, 'results')
import qaoa_noise as N
R = json.load(open('results/qaoa_noise_results.json'))
out = 'results/ibm_hw'; os.makedirs(out, exist_ok=True)
meta = {}
for r in R:
    if r['seed'] not in (0, 1): continue
    fam, s, enc, A = r['fam'], r['seed'], r['enc'], r['A']; L = r['layers'][0]
    prob = N.problem(fam, s, enc, A); qc, params = N.build(prob, enc, 1)
    b = qc.assign_parameters(dict(zip(params, L['x']))); b.measure(range(prob['n']), range(prob['n']))
    b = transpile(b, basis_gates=['cx', 'rz', 'sx', 'x', 'h', 'ry', 'rx'], optimization_level=1)
    name = f'{fam}_{enc}_s{s}'
    open(f'{out}/{name}.qasm', 'w').write(qasm2.dumps(b))
    feas = {int(i): float(prob['val'][i]) for i in np.nonzero(prob['ok'])[0]}
    meta[name] = dict(fam=fam, seed=s, enc=enc, n=prob['n'], opt=float(prob['opt']), feasible=feas,
                      ideal_p_opt=L['p_opt'], noisy_sim_p_opt=L['noisy']['p_opt'], noisy_sim_p_feas=L['noisy']['p_feas'])
json.dump(meta, open(f'{out}/meta.json', 'w'))
print(len(meta), 'circuits exported')
