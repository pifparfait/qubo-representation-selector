"""QOBLIB 07 (maximum independent set): penalized QUBO vs native constraint-preserving representation.
  qubo_A  : E = -sum x + A * sum_{ij in E} x_i x_j, single-bit SA (A=2 standard and A=1.2; the exact threshold is A>1)
  native  : SA over independent sets (add / remove / 1-1 swap), always feasible
            (quantum analogue: constraint-preserving mixer or Rydberg blockade)
Same number of proposed moves per read. Metric: rate of optimal reads, best size, feasibility."""
import sys, os, glob, json, time, numpy as np
from numba import njit
Q = 'external/QOBLIB/07-independentset'

def load(name):
    n = 0; E = []
    for l in open(f'{Q}/instances/{name}.gph'):
        if l.startswith('p'): n = int(l.split()[2])
        elif l.startswith('e'): a, b = map(int, l.split()[1:3]); E.append((a - 1, b - 1)) if a != b else None
    E = np.array(sorted({(min(a, b), max(a, b)) for a, b in E}), dtype=np.int64).reshape(-1, 2)
    deg = np.bincount(E.ravel(), minlength=n); ptr = np.zeros(n + 1, np.int64); ptr[1:] = np.cumsum(deg)
    adj = np.zeros(ptr[-1], np.int64); fill = ptr[:-1].copy()
    for a, b in E: adj[fill[a]] = b; fill[a] += 1; adj[fill[b]] = a; fill[b] += 1
    sol = glob.glob(f'{Q}/solutions/{name}.*.sol')[0]
    opt = sum(1 for l in open(sol) if l.strip() and not l.startswith('#'))
    return n, len(E), ptr, adj, opt

@njit(cache=True)
def sa_qubo(n, ptr, adj, A, steps, T0, T1, seed):
    np.random.seed(seed); x = np.zeros(n, np.int64); nb = np.zeros(n, np.int64)  # nb = neighbours in the set
    E = 0.0; best = -1; bestE = 1e18
    for t in range(steps):
        T = T0 * (T1 / T0) ** (t / steps); v = np.random.randint(n)
        d = (1.0 - A * nb[v]) if x[v] == 1 else (-1.0 + A * nb[v])
        if d <= 0 or np.random.random() < np.exp(-d / T):
            x[v] ^= 1; s = 1 if x[v] == 1 else -1; E += d
            for k in range(ptr[v], ptr[v + 1]): nb[adj[k]] += s
            if E < bestE: bestE = E
    # final read: size if feasible
    feas = True; size = 0
    for v in range(n):
        if x[v] == 1:
            size += 1
            if nb[v] > 0: feas = False
    return size if feas else -1

@njit(cache=True)
def sa_native(n, ptr, adj, steps, T0, T1, seed):
    np.random.seed(seed); x = np.zeros(n, np.int64); nb = np.zeros(n, np.int64); size = 0; best = 0
    for t in range(steps):
        T = T0 * (T1 / T0) ** (t / steps); v = np.random.randint(n)
        if x[v] == 1:  # remove: d = +1
            if np.random.random() < np.exp(-1.0 / T):
                x[v] = 0; size -= 1
                for k in range(ptr[v], ptr[v + 1]): nb[adj[k]] -= 1
        elif nb[v] == 0:  # add: d = -1
            x[v] = 1; size += 1
            for k in range(ptr[v], ptr[v + 1]): nb[adj[k]] += 1
        elif nb[v] == 1:  # swap 1-1: d = 0
            for k in range(ptr[v], ptr[v + 1]):
                u = adj[k]
                if x[u] == 1:
                    x[u] = 0
                    for kk in range(ptr[u], ptr[u + 1]): nb[adj[kk]] -= 1
                    break
            x[v] = 1
            for k in range(ptr[v], ptr[v + 1]): nb[adj[k]] += 1
        if size > best: best = size
    return size

if __name__ == '__main__':
    names = ['karate', 'chesapeake', 'johnson8-2-4', 'johnson8-4-4', 'hamming6-2', 'hamming6-4', 'sloane_1dc_64', 'MANN-a9',
             'keller4', 'C125-9', 'brock200-1', 'brock200-2', 'brock200-3', 'brock200-4', 'gen200_p0-9_44', 'c-fat200-1',
             'johnson16-2-4', 'sloane_1dc_128', 'sloane_2dc_128', 'frb45-21-3', 'frb50-23-3', 'brock400-1']
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 30; SW = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    out = []
    for nm in names:
        n, m, ptr, adj, opt = load(nm); steps = SW * n; t = time.time(); row = dict(name=nm, n=n, m=m, opt=opt)
        for lab, f in [('qubo_A2', lambda s: sa_qubo(n, ptr, adj, 2.0, steps, 2.0, 0.05, s)),
                       ('qubo_A1.2', lambda s: sa_qubo(n, ptr, adj, 1.2, steps, 2.0, 0.05, s)),
                       ('native', lambda s: sa_native(n, ptr, adj, steps, 2.0, 0.05, s))]:
            r = np.array([f(s) for s in range(R)])
            row[lab] = dict(hit=float((r == opt).mean()), feas=float((r >= 0).mean()), best=int(r.max()), mean_feas=float(r[r >= 0].mean()) if (r >= 0).any() else None)
        out.append(row)
        print(nm, n, m, 'opt', opt, ' '.join(f"{k}: {row[k]['hit']:.2f}/{row[k]['best']}/{row[k]['feas']:.2f}" for k in ('qubo_A2', 'qubo_A1.2', 'native')), f'{time.time()-t:.1f}s', flush=True)
    json.dump(out, open('results/qoblib/mis_results.json', 'w'), indent=1)
