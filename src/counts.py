"""Resources (qubits, terms, degree) of each TSP encoding; HUBO quadratized with dimod."""
import math, itertools, json, numpy as np, dimod
from collections import defaultdict

def pmul(a, b):
    r = defaultdict(float)
    for ka, va in a.items():
        for kb, vb in b.items(): r[ka | kb] += va * vb
    return r
def padd(*ps, w=None):
    r = defaultdict(float)
    for i, p in enumerate(ps):
        for k, v in p.items(): r[k] += v * (1 if w is None else w[i])
    return r

def build(enc, m, D, A):
    k = math.ceil(math.log2(m))
    if enc == 'onehot':
        I = {(p, c): {frozenset([f'x{p}_{c}']): 1.0} for p in range(m) for c in range(m)}
        own = {}
    elif enc == 'dw':
        def d(p, j):
            if j < 0: return {frozenset(): 1.0}
            if j >= m - 1: return {}
            return {frozenset([f'd{p}_{j}']): 1.0}
        I = {(p, c): padd(d(p, c - 1), d(p, c), w=[1, -1]) for p in range(m) for c in range(m)}
        own = padd(*[padd(d(p, j), pmul(d(p, j), d(p, j - 1)), w=[1, -1]) for p in range(m) for j in range(1, m - 1)])
    else:
        def lit(p, j, bit): return {frozenset([f'b{p}_{j}']): 1.0} if bit else {frozenset(): 1.0, frozenset([f'b{p}_{j}']): -1.0}
        def code(p, c):
            r = {frozenset(): 1.0}
            for j in range(k): r = pmul(r, lit(p, j, (c >> j) & 1))
            return r
        I = {(p, c): code(p, c) for p in range(m) for c in range(m)}
        own = padd(*[code(p, c) for p in range(m) for c in range(m, 2 ** k)])
    one = {frozenset(): 1.0}
    pen = []
    for c in range(m):
        s = padd(*[I[p, c] for p in range(m)], one, w=[1] * m + [-1]); pen.append(pmul(s, s))
    if enc == 'onehot':
        for p in range(m):
            s = padd(*[I[p, c] for c in range(m)], one, w=[1] * m + [-1]); pen.append(pmul(s, s))
    cost = [pmul(I[p, a], I[p + 1, b]) for p in range(m - 1) for a in range(m) for b in range(m) if a != b]
    cw = [D[a + 1, b + 1] for p in range(m - 1) for a in range(m) for b in range(m) if a != b]
    poly = padd(padd(*cost, w=cw), padd(*pen) if pen else {}, own, w=[1, A, A])
    # reduce x^2 = x (already so via frozenset); clean up
    return {kk: v for kk, v in poly.items() if abs(v) > 1e-12 and kk}

if __name__ == '__main__':
    out = {}
    for n in (8, 10, 16):
        m = n - 1; rng = np.random.default_rng(1)
        P = rng.random((n, 2)); D = np.linalg.norm(P[:, None] - P[None], axis=2)
        for enc in ('onehot', 'dw', 'binary'):
            poly = build(enc, m, D, 1.5 * D.max())
            deg = max(len(kk) for kk in poly)
            nv = len(set().union(*poly.keys()))
            row = dict(logical_qubits=nv, terms=len(poly), degree=deg)
            if deg > 2 and n <= 10:
                bp = dimod.BinaryPolynomial({tuple(sorted(kk)): v for kk, v in poly.items()}, 'BINARY')
                bqm = dimod.make_quadratic(bp, 5.0 * D.max() * 10, 'BINARY')
                row.update(qubits_after_quadratization=bqm.num_variables, quadratic_terms=bqm.num_interactions)
            elif deg <= 2:
                row.update(qubits_after_quadratization=nv, quadratic_terms=sum(len(kk) == 2 for kk in poly))
            out[f'{enc} n={n}'] = row
            print(enc, n, row, flush=True)
        out[f'native n={n}'] = dict(note='permutation; QAOA with an XY mixer uses m*m qubits without penalty, or log2(m!) bits in theory',
                                    log2_factorial=math.ceil(math.log2(math.factorial(m))))
    json.dump(out, open('results/counts.json', 'w'), indent=1)
