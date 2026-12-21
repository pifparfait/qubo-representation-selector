"""Hardware batch 2: 6 representations x 6 instances, QAOA p=1 with angles optimized without noise.
TSP 5 cities: binary, XY, Lehmer. GAP 5x3: domain-wall, XY, surjective."""
import sys, json, os, numpy as np
from multiprocessing import Pool
sys.path.insert(0, 'results'); sys.path.insert(0, 'results/vs2612')
import qaoa_noise as N, surj_qaoa as S
from qiskit import transpile, qasm2
OUT = 'results/hw2/circ'
CASES = [('tsp', 'binary', 1.0), ('tsp', 'xy', 1.0), ('tsp', 'lehmer', None), ('gap', 'dw', 0.5), ('gap', 'xy', 0.5), ('gap', 'surj', None)]

def job(a):
    fam, enc, A, s = a
    if A is None: prob = S.problem(fam, s, 'tsp_lehmer' if enc == 'lehmer' else 'gap_surj'); benc = 'binary'
    else: prob = N.problem(fam, s, enc, A); benc = enc
    L = N.optimize(prob, benc, P=1, seed=s)[0]
    qc, params = N.build(prob, benc, 1); b = qc.assign_parameters(dict(zip(params, L['x']))); b.measure(range(prob['n']), range(prob['n']))
    b = transpile(b, basis_gates=['cx', 'rz', 'sx', 'x', 'h', 'ry', 'rx'], optimization_level=1)
    name = f'{fam}_{enc}_s{s}'; open(f'{OUT}/{name}.qasm', 'w').write(qasm2.dumps(b))
    return name, dict(fam=fam, enc=enc, seed=s, n=prob['n'], opt=float(prob['opt']), ideal_p_opt=L['p_opt'],
                      rand_opt=float(prob['good'].mean()), feasible={int(i): float(prob['val'][i]) for i in np.nonzero(prob['ok'])[0]})

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); meta = {}
    jobs = [(f, e, A, s) for f, e, A in CASES for s in range(6)]
    with Pool(4) as p:
        for name, m in p.imap_unordered(job, jobs): meta[name] = m; print(name, round(m['ideal_p_opt'], 4), round(m['rand_opt'], 4), flush=True)
    json.dump(meta, open(f'{OUT}/meta.json', 'w'))
