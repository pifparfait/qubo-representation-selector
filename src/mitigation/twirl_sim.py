"""Simulation of the fix: section-wise twirling under a mixed coherent-error model
(extra phase on CZ + over-rotation on sx and x). Configurations: no twirling, total, cost only, mixer only,
initial state+cost. 20 randomizations x 300 shots. Instances 0-2 of TSP-XY, GAP-XY and TSP-binary."""
import sys, json, numpy as np
sys.path.insert(0, 'results'); sys.path.insert(0, 'results/mech')
import qaoa_noise as N, twirl as TW, mech_sim as MS
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, coherent_unitary_error
def nm(d, e):
    m = NoiseModel(basis_gates=['cz', 'rz', 'sx', 'x'])
    m.add_all_qubit_quantum_error(coherent_unitary_error(np.diag([1, 1, 1, np.exp(1j * d)])), ['cz'])
    R = np.cos(e / 2) * np.eye(2) - 1j * np.sin(e / 2) * np.array([[0, 1], [1, 0]])
    m.add_all_qubit_quantum_error(coherent_unitary_error(R), ['sx', 'x']); return m
CONF = {'plain': None, 'total': {0, 1, 2}, 'cost': {1}, 'mixer': {2}, 'prep+cost': {0, 1}}
if __name__ == '__main__':
    d, e = float(sys.argv[1]), float(sys.argv[2]); sim = AerSimulator(method='statevector'); noise = nm(d, e); out = []
    for fam, enc, A in [('tsp', 'binary', 1.0), ('gap', 'xy', 0.5), ('tsp', 'xy', 1.0)]:
        for s in range(3):
            prob = N.problem(fam, s, enc, A); L = N.optimize(prob, enc, P=1, seed=s)[0]
            t = transpile(TW.build_sections(N, prob, enc, L['x']), basis_gates=['cz', 'rz', 'sx', 'x'], optimization_level=1, seed_transpiler=1)
            groups = prob['groups'] if enc == 'xy' else None; row = dict(fam=fam, enc=enc, seed=s, ideal=L['p_opt'])
            for k, sec in CONF.items():
                rng = np.random.default_rng(100 + s); counts = {}
                circs = [t] if sec is None else [TW.twirl(t, sec, rng) for _ in range(20)]
                shots = 6000 if sec is None else 300
                for c in circs:
                    for kk, v in sim.run(c, noise_model=noise, shots=shots, seed_simulator=s).result().get_counts().items(): counts[kk] = counts.get(kk, 0) + v
                row[k] = MS.metrics(counts, prob, groups)
            out.append(row)
            print(fam, enc, s, ' '.join(f"{k}:{row[k][0]:.4f}/{row[k][1]:.3f}" + (f"/{row[k][2]:.2f}" if row[k][2] is not None else '') for k in CONF), flush=True)
            json.dump(out, open(f'results/mech/twirl_sim_{d}_{e}.json', 'w'), indent=1)
