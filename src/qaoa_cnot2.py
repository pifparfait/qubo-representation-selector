"""CNOTs per QAOA layer for the simulated cases (TSP 5 cities, GAP 5x3), routed to heavy-hex.
Permutation mixer: for each transposition of positions, exp(-i b SWAP_reg) with one ancilla:
H(a) · C-SWAP_reg · RX(2b)(a) · C-SWAP_reg · H(a)  (SWAP_reg = m Fredkin gates)."""
import sys, json, itertools, numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import CouplingMap
sys.path.insert(0, 'results')
from qaoa_cnot import gap_poly, tsp_poly, to_ising, circuit, count
from gap_enc import gen

cmap = CouplingMap.from_heavy_hex(7); out = {}
I = gen(np.random.default_rng(400000), 5, 3)
for enc in ('onehot', 'dw', 'binary', 'native'):
    poly, g = gap_poly(enc, I); out[f'GAP 5x3 {enc}'] = count(circuit(to_ising(poly), g), cmap); print('GAP', enc, out[f'GAP 5x3 {enc}'], flush=True)
for enc in ('onehot', 'dw', 'binary', 'native'):
    poly, g = tsp_poly(enc, 5); out[f'TSP 5 {enc}'] = count(circuit(to_ising(poly), g), cmap); print('TSP', enc, out[f'TSP 5 {enc}'], flush=True)
# permutation mixer (cost: distances only, no penalty)
m = 4; P = np.random.default_rng(1).random((5, 2)); D = np.linalg.norm(P[:, None] - P[None], axis=2)
from counts import pmul, padd
Ivar = {(p, c): {frozenset([f'x{p}_{c}']): 1.0} for p in range(m) for c in range(m)}
cost = padd(*[pmul(Ivar[p, a], Ivar[p + 1, b]) for p in range(m - 1) for a in range(m) for b in range(m) if a != b],
            w=[D[a + 1, b + 1] for p in range(m - 1) for a in range(m) for b in range(m) if a != b])
z = to_ising({k: v for k, v in cost.items() if k})
base = circuit(z, [[f'x{p}_{c}' for c in range(m)] for p in range(m)])
# remove the XY mixer from the base circuit: rebuild the cost part only
vs = sorted(set().union(*z.keys())); idx = {v: i for i, v in enumerate(vs)}
qc = QuantumCircuit(m * m + 1); anc = m * m
for p in range(m): qc.x(idx[f'x{p}_{p}'])
for k, c in z.items():
    q = sorted(idx[v] for v in k)
    for a, b in zip(q, q[1:]): qc.cx(a, b)
    qc.rz(0.6 * c, q[-1])
    for a, b in reversed(list(zip(q, q[1:]))): qc.cx(a, b)
for p1, p2 in itertools.combinations(range(m), 2):
    qc.h(anc)
    for c in range(m): qc.cswap(anc, idx[f'x{p1}_{c}'], idx[f'x{p2}_{c}'])
    qc.rx(0.8, anc)
    for c in range(m): qc.cswap(anc, idx[f'x{p1}_{c}'], idx[f'x{p2}_{c}'])
    qc.h(anc)
out['TSP 5 perm'] = count(qc, cmap); print('TSP perm', out['TSP 5 perm'])
json.dump(out, open('results/qaoa_cnot2.json', 'w'), indent=1)
