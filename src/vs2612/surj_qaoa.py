"""Carries the idea of arXiv:2612.19771 (penalty-free surjective codes) over to our families with coupled
constraints, and compares it with the representations already measured (qaoa_noise_results.json), same instances and protocol:
  tsp_lehmer : 5-city TSP, permutation of the 4 free cities in Lehmer code, 5 qubits; codes 24..31
               duplicate permutations 0..7 (like Surj-Adj). Every bitstring is a valid tour: no penalty.
  gap_surj   : GAP 5x3, 2 qubits per task, the spare code (3) duplicates agent 0 (Surj-Adj). The capacity
               remains a global constraint: unbalanced penalty, as in 'binary'.
  gap_surjopt: the same, but the spare code goes to the cheapest agent of each task (analogous to Surj-Opt).
QAOA p=1 (and ideal p=2), ideal and with FakeTorino noise, 1000 shots; exports QASM of seeds 0 and 1 for ibm_fez."""
import sys, json, math, itertools, os, numpy as np
sys.path.insert(0, 'results')
import qaoa_sim as Q, qaoa_noise as N, tsp_enc as T
from qiskit import transpile, qasm2

def lehmer_perms(m):
    P = list(itertools.permutations(range(m)))  # lexicographic order = Lehmer rank
    return P

def problem(fam, s, enc):
    if fam == 'tsp':
        D = Q.tsp_inst(s); m = 4; P = lehmer_perms(m); n = math.ceil(math.log2(len(P)))
        idx = np.array([x if x < len(P) else x - len(P) for x in range(2 ** n)])
        X = np.array([[[1.0 if P[i][pos] == c else 0.0 for c in range(m)] for pos in range(m)] for i in idx])
        val = T.tour_len(D, X); ok = np.ones(2 ** n, bool); E = val.copy(); groups = None
    else:
        I = Q.gap_inst(s); J, M = I['J'], I['M']; kb = 2; n = J * kb
        c, Apen, l1, l2 = Q.G.params(I, 0.5, 0.3); w, cap = I['w'].astype(float), I['cap'].astype(float)
        B = Q.allbits(n); R = len(B); v = (B.reshape(R, J, kb) * (1 << np.arange(kb))).sum(-1).astype(int)
        spare = np.zeros(J, int) if enc == 'gap_surj' else I['cost'].argmin(1)
        v = np.where(v >= M, spare[None, :], v)
        X = (v[..., None] == np.arange(M)).astype(float); load = (X * w[None, :, None]).sum(1); h = cap[None] - load
        E = (X * c[None]).sum((1, 2)) + (-l1 * h + l2 * h * h).sum(1)
        ok = (load <= cap[None] + 1e-9).all(1); val = (X * I['cost'][None]).sum((1, 2)); groups = None
    opt = val[ok].min(); good = ok & (val <= opt + 1e-9)
    En = (E - E.min()) / (E.std() + 1e-12)
    return dict(En=En, ok=ok, good=good, val=val, opt=opt, n=n, groups=groups)

def job(a):
    fam, s, enc = a
    prob = problem(fam, s, enc); layers = N.optimize(prob, 'binary', P=2, seed=s)
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime.fake_provider import FakeTorino
    be = FakeTorino(); sim = AerSimulator.from_backend(be); L = layers[0]
    qc, params = N.build(prob, 'binary', 1); b = qc.assign_parameters(dict(zip(params, L['x']))); b.measure(range(prob['n']), range(prob['n']))
    tq = transpile(b, be, optimization_level=3, seed_transpiler=1)
    counts = sim.run(tq, shots=1000, seed_simulator=s).result().get_counts()
    L['noisy'] = N.metrics(counts, prob); L['twoq'] = sum(v for k, v in tq.count_ops().items() if k in ('cz', 'cx', 'ecr'))
    return dict(fam=fam, seed=s, enc=enc, n=prob['n'], random_opt_uniform=float(prob['good'].mean()),
                random_feas_uniform=float(prob['ok'].mean()), layers=layers), prob, b

if __name__ == '__main__':
    out_dir = 'results/vs2612'; hw = f'{out_dir}/ibm_hw'; os.makedirs(hw, exist_ok=True)
    jobs = [('tsp', s, 'tsp_lehmer') for s in range(3)] + [('gap', s, e) for e in ('gap_surj', 'gap_surjopt') for s in range(3)]
    res, meta = [], {}
    from multiprocessing import Pool
    with Pool(3) as pool:
        for r, prob, b in pool.imap_unordered(job, jobs):
            res.append(r); L = r['layers'][0]
            print(r['enc'], r['seed'], 'n', r['n'], 'ideal p1', round(L['p_opt'], 4), 'p2', round(r['layers'][1]['p_opt'], 4),
                  'noisy', L['noisy']['p_opt'], 'random', round(r['random_opt_uniform'], 4), '2q', L['twoq'], flush=True)
            if r['seed'] in (0, 1):
                name = f"{r['fam']}_{r['enc'].split('_', 1)[1]}_s{r['seed']}"
                bb = transpile(b, basis_gates=['cx', 'rz', 'sx', 'x', 'h', 'ry', 'rx'], optimization_level=1)
                open(f'{hw}/{name}.qasm', 'w').write(qasm2.dumps(bb))
                meta[name] = dict(fam=r['fam'], seed=r['seed'], enc=r['enc'], n=r['n'], opt=float(prob['opt']),
                                  feasible={int(i): float(prob['val'][i]) for i in np.nonzero(prob['ok'])[0]},
                                  ideal_p_opt=L['p_opt'], noisy_sim_p_opt=L['noisy']['p_opt'], noisy_sim_p_feas=L['noisy']['p_feas'])
            json.dump(res, open(f'{out_dir}/surj_qaoa_results.json', 'w')); json.dump(meta, open(f'{hw}/meta.json', 'w'))
    print('done')
