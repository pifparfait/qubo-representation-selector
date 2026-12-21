"""QAOA as real qiskit circuits for 5-city TSP and GAP 5x3, with the noise of an IBM processor (FakeTorino, Heron).
Angles optimized without noise on the SAME circuit (Trotter included); then run: ideal, with simulated noise
and (in another script) on hardware. Cost = normalized energy from the exact simulator, converted to a Z polynomial by WHT."""
import sys, json, math, itertools, time, numpy as np
from scipy.optimize import minimize
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import XXPlusYYGate, StatePreparation
from qiskit.quantum_info import Statevector
sys.path.insert(0, 'results')
import qaoa_sim as Q

def wht_terms(En, n):
    c = En.astype(float).copy(); h = 1
    while h < len(c):
        c = c.reshape(-1, 2, h); a, b = c[:, 0, :].copy(), c[:, 1, :].copy(); c[:, 0, :] = a + b; c[:, 1, :] = a - b; c = c.reshape(-1); h *= 2
    c /= len(c)
    return {S: float(c[S]) for S in range(1, len(c)) if abs(c[S]) > 1e-9}

def problem(fam, s, enc, A):
    """Returns the energy over the full space of the data qubits, masks (feasible, optimal) and groups."""
    if fam == 'tsp':
        D = Q.tsp_inst(s); m = 4
        base = Q.tsp_penalized('onehot', D, A)  # masks over 16 one-hot bits
        if enc in ('onehot', 'dw', 'binary'): P = Q.tsp_penalized(enc, D, A); E = P['E']; ok, val = P['ok'], P['val']; n = P['n']
        else:
            import tsp_enc as T
            B = Q.allbits(16); X = B.reshape(-1, m, m); L = T.tour_len(D, X); col = ((X.sum(1) - 1) ** 2).sum(1)
            E = L + (A * D.max() * col if enc == 'xy' else 0); ok, val = base['ok'], base['val']; n = 16
        groups = [[p * m + c for c in range(m)] for p in range(m)]
    else:
        I = Q.gap_inst(s); J, M = I['J'], I['M']
        if enc in ('onehot', 'dw', 'binary'): P = Q.gap_penalized(enc, I, A); E = P['E']; ok, val = P['ok'], P['val']; n = P['n']
        else:
            P1 = Q.gap_penalized('onehot', I, A); c, Apen, l1, l2 = Q.G.params(I, A, 0.3)
            B = Q.allbits(J * M); X = B.reshape(-1, J, M); w = I['w'].astype(float); cap = I['cap'].astype(float)
            h = cap[None] - (X * w[None, :, None]).sum(1); E = (X * c[None]).sum((1, 2)) + (-l1 * h + l2 * h * h).sum(1)
            ok, val = P1['ok'], P1['val']; n = J * M
        groups = [[j * M + mm for mm in range(M)] for j in range(J)]
    opt = val[ok].min(); good = ok & (val <= opt + 1e-9)
    En = (E - E.min()) / (E.std() + 1e-12)
    return dict(En=En, ok=ok, good=good, val=val, opt=opt, n=n, groups=groups)

def w_state(k):
    v = np.zeros(2 ** k); v[[1 << i for i in range(k)]] = k ** -0.5; return v

def build(prob, enc, p):
    n = prob['n']; anc = 1 if enc == 'perm' else 0
    qc = QuantumCircuit(n + anc, n); g = ParameterVector('g', p); b = ParameterVector('b', p)
    terms = wht_terms(prob['En'], n)
    if enc in ('onehot', 'dw', 'binary'): qc.h(range(n))
    elif enc == 'xy':
        for grp in prob['groups']: qc.append(StatePreparation(w_state(len(grp))), grp)
    else:  # perm: identity permutation
        for i, grp in enumerate(prob['groups']): qc.x(grp[i])
    for l in range(p):
        for S, cS in terms.items():
            q = [i for i in range(n) if (S >> i) & 1]
            for a, bb in zip(q, q[1:]): qc.cx(a, bb)
            qc.rz(2 * cS * g[l], q[-1])
            for a, bb in reversed(list(zip(q, q[1:]))): qc.cx(a, bb)
        if enc in ('onehot', 'dw', 'binary'): qc.rx(2 * b[l], range(n))
        elif enc == 'xy':
            for grp in prob['groups']:
                k = len(grp); pairs = [(grp[i], grp[(i + 1) % k]) for i in range(k)] if k > 2 else [(grp[0], grp[1])]
                for i, (x, y) in enumerate(pairs[0::2] + pairs[1::2]): qc.append(XXPlusYYGate(2 * b[l]), [x, y])
        else:
            a = n; G = prob['groups']
            for p1, p2 in itertools.combinations(range(len(G)), 2):
                qc.h(a)
                for c in range(len(G)): qc.cswap(a, G[p1][c], G[p2][c])
                qc.rx(2 * b[l], a)
                for c in range(len(G)): qc.cswap(a, G[p1][c], G[p2][c])
                qc.h(a)
    return qc, list(g) + list(b)

_AER = {}
def probs_ideal(qc, params, x, n):
    from qiskit_aer import AerSimulator
    key = id(qc)
    if key not in _AER:
        sim = AerSimulator(method='statevector')
        t = transpile(qc, basis_gates=['cx', 'rz', 'sx', 'x', 'h', 'rx', 'ry', 'u'], optimization_level=1)
        t = t.copy(); t.save_probabilities(list(range(n)))
        _AER[key] = (sim, t, qc)  # keep qc so that its id is not reused
    sim, t, _ = _AER[key]
    b = t.assign_parameters({p: v for p, v in zip(params, x) if p in t.parameters})
    return np.asarray(sim.run(b).result().data(0)['probabilities'])

def optimize(prob, enc, P=2, seed=0):
    out = []; prev = None; rng = np.random.default_rng(seed); n = prob['n']
    for p in range(1, P + 1):
        qc, params = build(prob, enc, p)
        f = lambda x: float(probs_ideal(qc, params, x, n) @ prob['En'])
        if p == 1:
            grid = [(gg, bb) for gg in np.linspace(0.05, 1.5, 9) for bb in np.linspace(0.05, 1.5, 9)]
            x0 = np.array(min(grid, key=lambda z: f(np.array(z))))
        else:
            x0 = np.concatenate([np.repeat(prev[:p - 1], 2)[:p] if p == 2 else prev[:p], np.repeat(prev[p - 1:], 2)[:p]])
        r = minimize(f, x0, method='Nelder-Mead', options=dict(maxiter=80 * p, xatol=1e-3, fatol=1e-4))
        prev = r.x; pr = probs_ideal(qc, params, r.x, n)
        out.append(dict(p=p, x=r.x.tolist(), E=float(r.fun), p_opt=float(pr[prob['good']].sum()), p_feas=float(pr[prob['ok']].sum())))
    return out

CASES = {'tsp': {'onehot': 1.0, 'dw': 0.5, 'binary': 1.0, 'xy': 1.0, 'perm': 0.0},
         'gap': {'onehot': 0.5, 'dw': 0.5, 'binary': 0.5, 'xy': 0.5}}

def metrics(counts, prob):
    tot = sum(counts.values()); po = pf = 0; gaps = []
    for k, v in counts.items():
        i = int(k.replace(' ', ''), 2)
        if prob['ok'][i]:
            pf += v; gaps += [100 * (prob['val'][i] - prob['opt']) / prob['opt']] * v
            if prob['good'][i]: po += v
    return dict(p_opt=po / tot, p_feas=pf / tot, gap_med=float(np.median(gaps)) if gaps else None, best_found=bool(po > 0))

def job(a):
    fam, s, enc = a; t = time.time(); A = CASES[fam][enc]
    prob = problem(fam, s, enc, A); layers = optimize(prob, enc, seed=s)
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime.fake_provider import FakeTorino
    be = FakeTorino(); sim = AerSimulator.from_backend(be); out = []
    for L in layers:
        if L['p'] > 1: out.append(dict(**L)); continue  # noisy runs only at p=1 (what runs on hardware)
        qc, params = build(prob, enc, L['p']); bound = qc.assign_parameters(dict(zip(params, L['x'])))
        bound.measure(range(prob['n']), range(prob['n']))
        tq = transpile(bound, be, optimization_level=3, seed_transpiler=1)
        counts = sim.run(tq, shots=1000, seed_simulator=s).result().get_counts()
        ops = tq.count_ops(); twoq = sum(v for k, v in ops.items() if k in ('cz', 'cx', 'ecr'))
        out.append(dict(**L, noisy=metrics(counts, prob), twoq=twoq, depth=tq.depth()))
    rnd = float(prob['good'].sum() / len(prob['good']))
    return dict(fam=fam, seed=s, enc=enc, A=A, n=prob['n'], random_opt_uniform=rnd, layers=out, secs=time.time() - t)

if __name__ == '__main__':
    NI = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    jobs = [(fam, s, enc) for fam in CASES for enc in CASES[fam] for s in range(NI)]
    from multiprocessing import Pool
    res = []
    with Pool(4) as pool:
        for r in pool.imap_unordered(job, jobs):
            res.append(r); print(r['fam'], r['enc'], r['seed'], [(L['p'], round(L['p_opt'], 3), L.get('noisy', {}).get('p_opt'), L.get('twoq')) for L in r['layers']], round(r['secs']), 's', flush=True)
            json.dump(res, open('results/qaoa_noise_results.json', 'w'))
    print('done')
