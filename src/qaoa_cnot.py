"""Gate cost of ONE QAOA layer per representation, routed to heavy-hex (115 qubits, qiskit).
GAP 12x4 and 6-city TSP. Counts logical CNOTs (all-to-all) and after routing, and depth."""
import sys, json, math, itertools, numpy as np
from collections import defaultdict
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import XXPlusYYGate
from qiskit.transpiler import CouplingMap
sys.path.insert(0, 'results')
from counts import build, pmul, padd
from gap_enc import gen

def to_ising(poly):
    """x = (1 - z)/2 ; returns {frozenset(vars): coef} of Z strings."""
    out = defaultdict(float)
    for k, v in poly.items():
        k = list(k); d = len(k)
        for r in range(d + 1):
            for sub in itertools.combinations(k, r):
                out[frozenset(sub)] += v * (-1) ** r / 2 ** d
    return {k: v for k, v in out.items() if k and abs(v) > 1e-12}

def circuit(z, groups=None):
    vs = sorted(set().union(*z.keys())); idx = {v: i for i, v in enumerate(vs)}; n = len(vs)
    qc = QuantumCircuit(n)
    if groups is None: qc.h(range(n))
    else:  # feasible initial state: one 1 per group
        for g in groups: qc.x(idx[g[0]])
    for k, c in z.items():
        q = sorted(idx[v] for v in k)
        for a, b in zip(q, q[1:]): qc.cx(a, b)
        qc.rz(2 * 0.3 * c, q[-1])
        for a, b in reversed(list(zip(q, q[1:]))): qc.cx(a, b)
    if groups is None: qc.rx(0.4, range(n))
    else:
        for g in groups:
            ring = [idx[v] for v in g]
            for a, b in zip(ring, ring[1:] + ring[:1]):
                if len(ring) > 2 or a < b: qc.append(XXPlusYYGate(0.4), [a, b])
    return qc

def count(qc, cmap):
    lg = transpile(qc, basis_gates=['cx', 'rz', 'sx', 'x'], optimization_level=1, seed_transpiler=1)
    rt = transpile(qc, coupling_map=cmap, basis_gates=['cx', 'rz', 'sx', 'x'], optimization_level=1, seed_transpiler=1)
    return dict(qubits=qc.num_qubits, cx_logical=lg.count_ops().get('cx', 0), cx_routed=rt.count_ops().get('cx', 0), depth=rt.depth())

def gap_poly(enc, I, A=1.0, l2=0.05):
    J, M, w, cost = I['J'], I['M'], I['w'], I['cost']; kb = math.ceil(math.log2(M))
    def X(j, m):
        if enc in ('onehot', 'native'): return {frozenset([f'x{j}_{m}']): 1.0}
        if enc == 'dw':
            d = lambda t: {frozenset(): 1.0} if t < 0 else ({} if t >= M - 1 else {frozenset([f'd{j}_{t}']): 1.0})
            return padd(d(m - 1), d(m), w=[1, -1])
        r = {frozenset(): 1.0}
        for t in range(kb):
            r = pmul(r, {frozenset([f'b{j}_{t}']): 1.0} if (m >> t) & 1 else {frozenset(): 1.0, frozenset([f'b{j}_{t}']): -1.0})
        return r
    terms, ws = [], []
    for j in range(J):
        for m in range(M): terms.append(X(j, m)); ws.append(float(cost[j, m]))
    for m in range(M):
        load = padd(*[X(j, m) for j in range(J)], w=[float(w[j]) for j in range(J)]); terms.append(pmul(load, load)); ws.append(l2)
    if enc == 'onehot':
        for j in range(J):
            s = padd(*[X(j, m) for m in range(M)], {frozenset(): 1.0}, w=[1] * M + [-1]); terms.append(pmul(s, s)); ws.append(A)
    poly = {k: v for k, v in padd(*terms, w=ws).items() if k and abs(v) > 1e-12}
    groups = [[f'x{j}_{m}' for m in range(M)] for j in range(J)] if enc == 'native' else None
    return poly, groups

def tsp_poly(enc, n):
    P = np.random.default_rng(1).random((n, 2)); D = np.linalg.norm(P[:, None] - P[None], axis=2); m = n - 1
    if enc != 'native': return build(enc, m, D, D.max()), None
    # partial native: XY mixer per position (one city per position), columns penalized
    I = {(p, c): {frozenset([f'x{p}_{c}']): 1.0} for p in range(m) for c in range(m)}
    one = {frozenset(): 1.0}; pen = []
    for c in range(m):
        s = padd(*[I[p, c] for p in range(m)], one, w=[1] * m + [-1]); pen.append(pmul(s, s))
    cost = [pmul(I[p, a], I[p + 1, b]) for p in range(m - 1) for a in range(m) for b in range(m) if a != b]
    cw = [D[a + 1, b + 1] for p in range(m - 1) for a in range(m) for b in range(m) if a != b]
    poly = padd(padd(*cost, w=cw), padd(*pen), w=[1, D.max()])
    return {k: v for k, v in poly.items() if k and abs(v) > 1e-12}, [[f'x{p}_{c}' for c in range(m)] for p in range(m)]

if __name__ == '__main__':
    cmap = CouplingMap.from_heavy_hex(7); out = {}
    I = gen(np.random.default_rng(3), 12, 4)
    for enc in ('onehot', 'dw', 'binary', 'native'):
        poly, g = gap_poly(enc, I); r = count(circuit(to_ising(poly), g), cmap); out[f'GAP 12x4 {enc}'] = r; print('GAP', enc, r, flush=True)
    for enc in ('onehot', 'dw', 'binary', 'native'):
        poly, g = tsp_poly(enc, 6); r = count(circuit(to_ising(poly), g), cmap); out[f'TSP 6 {enc}'] = r; print('TSP', enc, r, flush=True)
    json.dump(out, open('results/qaoa_cnot.json', 'w'), indent=1)
