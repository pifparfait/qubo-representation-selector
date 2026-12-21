"""Physical qubits after embedding (minorminer) on Pegasus P16 (Advantage) and Zephyr Z12 (Advantage2-like).
TSP: one-hot, domain-wall, quadratized binary. GAP: one-hot, domain-wall, quadratized binary (unbalanced capacity)."""
import sys, json, time, math, itertools, numpy as np, dimod, minorminer, networkx as nx
import dwave_networkx as dnx
sys.path.insert(0, 'results')
from counts import build, pmul, padd
from gap_enc import insts as gap_insts, params

def tsp_D(n):
    P = np.random.default_rng(1).random((n, 2)); return np.linalg.norm(P[:, None] - P[None], axis=2)

def tsp_graph(enc, n):
    D = tsp_D(n); poly = build(enc, n - 1, D, 1.0 * D.max())
    if max(len(k) for k in poly) > 2:
        bp = dimod.BinaryPolynomial({tuple(sorted(k)): v for k, v in poly.items()}, 'BINARY')
        bqm = dimod.make_quadratic(bp, 10 * D.max(), 'BINARY')
    else:
        bqm = dimod.BinaryQuadraticModel({}, {}, 0, 'BINARY')
        for k, v in poly.items():
            k = tuple(k)
            if len(k) == 1: bqm.add_linear(k[0], v)
            else: bqm.add_quadratic(k[0], k[1], v)
    return bqm

def gap_graph(enc, key):
    I = gap_insts(key)[0]; J, M = I['J'], I['M']; w = I['w']
    kb = math.ceil(math.log2(M))
    def X(j, m):  # indicator polynomial
        if enc == 'onehot': return {frozenset([f'x{j}_{m}']): 1.0}
        if enc == 'dw':
            d = lambda t: {frozenset(): 1.0} if t < 0 else ({} if t >= M - 1 else {frozenset([f'd{j}_{t}']): 1.0})
            return padd(d(m - 1), d(m), w=[1, -1])
        r = {frozenset(): 1.0}
        for t in range(kb):
            r = pmul(r, {frozenset([f'b{j}_{t}']): 1.0} if (m >> t) & 1 else {frozenset(): 1.0, frozenset([f'b{j}_{t}']): -1.0})
        return r
    terms = []
    for m in range(M):
        load = padd(*[X(j, m) for j in range(J)], w=[float(w[j]) for j in range(J)])
        terms.append(pmul(load, load))
    if enc == 'onehot':
        for j in range(J):
            s = padd(*[X(j, m) for m in range(M)], {frozenset(): 1.0}, w=[1] * M + [-1]); terms.append(pmul(s, s))
    poly = {k: v for k, v in padd(*terms).items() if k and abs(v) > 1e-12}
    if max(len(k) for k in poly) > 2:
        bp = dimod.BinaryPolynomial({tuple(sorted(k)): v for k, v in poly.items()}, 'BINARY')
        return dimod.make_quadratic(bp, 1000.0, 'BINARY')
    bqm = dimod.BinaryQuadraticModel({}, {}, 0, 'BINARY')
    for k, v in poly.items():
        k = tuple(k)
        if len(k) == 1: bqm.add_linear(k[0], v)
        else: bqm.add_quadratic(k[0], k[1], v)
    return bqm

TARGETS = {'pegasus_P16': dnx.pegasus_graph(16), 'zephyr_Z12': dnx.zephyr_graph(12, 4)}

def embed(bqm, T, tries=3, timeout=120):
    src = [(u, v) for (u, v) in bqm.quadratic]
    best = None
    for t in range(tries):
        e = minorminer.find_embedding(src, T, random_seed=t, timeout=timeout, chainlength_patience=20)
        if e:
            phys = sum(len(c) for c in e.values()); mx = max(len(c) for c in e.values())
            if best is None or phys < best[0]: best = (phys, mx)
    return best

if __name__ == '__main__':
    cases = [('tsp', e, n) for n in (8, 10, 12) for e in ('onehot', 'dw', 'binary')] + \
            [('gap', e, k) for k in ('20x5', '30x6') for e in ('onehot', 'dw', 'binary')]
    out = {}
    for fam, enc, size in cases:
        t = time.time()
        try:
            bqm = tsp_graph(enc, size) if fam == 'tsp' else gap_graph(enc, size)
        except Exception as ex:
            print(fam, enc, size, 'build fail', ex, flush=True); continue
        row = dict(logical=bqm.num_variables, couplers=bqm.num_interactions)
        for tn, T in TARGETS.items():
            r = embed(bqm, T)
            row[tn] = dict(physical=r[0], max_chain=r[1]) if r else None
        key = f'{fam} {enc} {size}'; out[key] = row
        print(key, row, round(time.time() - t), 's', flush=True)
        json.dump(out, open('results/embed_results.json', 'w'), indent=1)
