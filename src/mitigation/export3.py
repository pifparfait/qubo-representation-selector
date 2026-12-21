"""Circuits with barriers per section (initial state | cost | mixer | measurement) for the extended ablation:
TSP-XY, GAP-XY and TSP-binary, instances 0-5, p=1 with angles optimized without noise."""
import sys, json, os, numpy as np
from multiprocessing import Pool
sys.path.insert(0, 'results'); sys.path.insert(0, 'results/mech')
import qaoa_noise as N, twirl as TW
from qiskit import transpile, qasm2
OUT = 'results/mech/hw4'
def job(a):
    fam, enc, A, s = a; prob = N.problem(fam, s, enc, A); L = N.optimize(prob, enc, P=1, seed=s)[0]
    c = transpile(TW.build_sections(N, prob, enc, L['x']), basis_gates=['cx', 'rz', 'sx', 'x', 'h', 'ry', 'rx'], optimization_level=1)
    name = f'{fam}_{enc}_s{s}'; open(f'{OUT}/{name}.qasm', 'w').write(qasm2.dumps(c))
    return name, dict(fam=fam, enc=enc, seed=s, n=prob['n'], opt=float(prob['opt']), ideal_p_opt=L['p_opt'], groups=prob['groups'] if enc == 'xy' else None,
                      feasible={int(i): float(prob['val'][i]) for i in np.nonzero(prob['ok'])[0]})
if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); meta = {}
    with Pool(2) as p:
        for name, m in p.imap_unordered(job, [(f, e, A, s) for f, e, A in [('tsp', 'xy', 1.0), ('gap', 'xy', 0.5), ('tsp', 'binary', 1.0)] for s in range(6)]):
            meta[name] = m; print(name, round(m['ideal_p_opt'], 4), flush=True)
    json.dump(meta, open(f'{OUT}/meta.json', 'w'))
