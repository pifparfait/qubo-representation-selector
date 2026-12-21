"""Mechanism: why does twirling help the binary encoding and degrade XY?
QAOA circuits p=1 (angles optimized without noise) translated to Heron-type gates {cz, rz, sx, x} without routing.
Noise models (one at a time), in a COHERENT version (fixed unitary) and a TWIRLED version (equivalent Pauli channel,
p_P = |Tr(P U)/d|^2, which is exactly what Pauli twirling produces):
  cz_phase : after each CZ, extra conditional phase diag(1,1,1,e^{i d})
  sx_over  : after each sx, over-rotation RX(e)
  zz_idle  : after each CZ, residual ZZ exp(-i a ZZ/2) (crosstalk)
Also 'twirl_Z': twirling with {I,Z}^2 only around CZ (our proposal), which leaves any diagonal error untouched.
Metrics: P(opt) and subspace retention (each one-hot group with weight 1) for XY; P(opt) and feasibility for binary."""
import sys, json, itertools, numpy as np
sys.path.insert(0, 'results')
import qaoa_noise as N
from qiskit import transpile
from qiskit.quantum_info import Pauli, Operator
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, coherent_unitary_error, pauli_error

def twirl(U):
    n = int(np.log2(U.shape[0])); out = []
    for lab in itertools.product('IXYZ', repeat=n):
        P = Pauli(''.join(lab)).to_matrix(); c = np.trace(P @ U) / 2 ** n; p = abs(c) ** 2
        if p > 1e-12: out.append((''.join(lab), p))
    s = sum(p for _, p in out); return [(l, p / s) for l, p in out]

def ztwirl(U):  # average over {I,Z}^n: only partially removes the off-diagonal elements in the Z basis
    n = int(np.log2(U.shape[0])); ops = []
    for lab in itertools.product('IZ', repeat=n):
        P = Pauli(''.join(lab)).to_matrix(); ops.append(P @ U @ P)
    return ops  # uniform mixture of unitaries

def noise(kind, mode, mag):
    nm = NoiseModel(basis_gates=['cz', 'rz', 'sx', 'x'])
    if kind == 'cz_phase': U = np.diag([1, 1, 1, np.exp(1j * mag)]); g = 'cz'
    elif kind == 'zz_idle': U = np.diag(np.exp(-1j * mag / 2 * np.array([1, -1, -1, 1]))); g = 'cz'
    elif kind == 'sx_over': U = Operator.from_label('I').data; U = np.cos(mag / 2) * np.eye(2) - 1j * np.sin(mag / 2) * np.array([[0, 1], [1, 0]]); g = 'sx'
    elif kind == 'cz_xy':  # number-conserving coherent error: residual XX+YY rotation
        X = np.array([[0, 1], [1, 0]]); Y = np.array([[0, -1j], [1j, 0]]); H = np.kron(X, X) + np.kron(Y, Y)
        w, V = np.linalg.eigh(H); U = V @ np.diag(np.exp(-1j * mag / 2 * w)) @ V.conj().T; g = 'cz'
    if mode == 'coherent': err = coherent_unitary_error(U)
    elif mode == 'twirled': err = pauli_error(twirl(U))
    elif mode == 'ztwirl':
        from qiskit_aer.noise import mixed_unitary_error
        ops = ztwirl(U) if g == 'cz' else [U]; err = mixed_unitary_error([(o, 1 / len(ops)) for o in ops])
    nm.add_all_qubit_quantum_error(err, [g]); return nm

def metrics(counts, prob, groups):
    tot = sum(counts.values()); po = pf = sub = 0
    for k, v in counts.items():
        i = int(k, 2)
        if prob['good'][i]: po += v
        if prob['ok'][i]: pf += v
        if groups is not None:
            bits = [(i >> q) & 1 for q in range(prob['n'])]
            if all(sum(bits[q] for q in g) == 1 for g in groups): sub += v
    return po / tot, pf / tot, (sub / tot if groups is not None else None)

if __name__ == '__main__':
    cases = [('tsp', 'xy', 1.0), ('gap', 'xy', 0.5), ('tsp', 'binary', 1.0)]
    grid = [('cz_phase', 0.3), ('zz_idle', 0.3), ('cz_xy', 0.3), ('sx_over', 0.15)]
    sim = AerSimulator(method='statevector'); out = []
    for fam, enc, A in cases:
        for s in range(3):
            prob = N.problem(fam, s, enc, A); L = N.optimize(prob, enc, P=1, seed=s)[0]
            qc, params = N.build(prob, enc, 1); b = qc.assign_parameters(dict(zip(params, L['x']))); b.measure(range(prob['n']), range(prob['n']))
            t = transpile(b, basis_gates=['cz', 'rz', 'sx', 'x'], optimization_level=1, seed_transpiler=1)
            groups = prob['groups'] if enc == 'xy' else None
            row = dict(fam=fam, enc=enc, seed=s, ideal=L['p_opt'], ncz=t.count_ops().get('cz', 0))
            for kind, mag in grid:
                for mode in ('coherent', 'twirled', 'ztwirl'):
                    if kind == 'sx_over' and mode == 'ztwirl': continue
                    c = sim.run(t, noise_model=noise(kind, mode, mag), shots=4000, seed_simulator=s).result().get_counts()
                    row[f'{kind}_{mode}'] = metrics(c, prob, groups)
            out.append(row)
            print(fam, enc, s, 'CZ', row['ncz'], 'ideal %.3f' % row['ideal'], ' '.join(f"{k}:{v[0]:.3f}/{v[2] if v[2] is not None else v[1]:.2f}" for k, v in row.items() if isinstance(v, tuple)), flush=True)
            json.dump(out, open('results/mech/mech_sim.json', 'w'), indent=1)
