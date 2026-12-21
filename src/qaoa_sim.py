"""Exact (statevector) QAOA simulation: penalties with an X mixer versus constraint-preserving
mixers. 5-city TSP (city 0 fixed, m=4) and scheduling GAP 5x3.
  Penalized, full 2^n space, initial state |+>^n, X mixer:
     onehot, dw (domain-wall), binary (HUBO)
  Constraints in the mixer (exact in the subspace the mixer preserves):
     xy      : XY ring per one-hot group (TSP: per position, columns penalized; GAP: per task, capacity penalized)
     perm    : TSP, permutation mixer (sum of transpositions), no penalty
     hard    : GAP, reassignment mixer restricted to assignments that satisfy the capacity (ideal, expensive on hardware)
Angles optimized by minimizing <E> (L-BFGS-B), initialized by interpolation from p-1 plus random restarts."""
import sys, json, math, itertools, time, numpy as np
from scipy.optimize import minimize
from multiprocessing import Pool
sys.path.insert(0, 'results')
import tsp_enc as T
import gap_enc as G

def allbits(n):
    return ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(float)

# ------------------------- problems -------------------------
def tsp_inst(s, n=5):
    P = np.random.default_rng(300000 + s).random((n, 2)); return np.linalg.norm(P[:, None] - P[None], axis=2)

def tsp_penalized(enc, D, Arel):
    m = len(D) - 1; nb = T.ENC[enc][1](m); B = allbits(nb)
    T.DW_W[0] = 3.0
    E, X = T.energy(enc, B, D, Arel * D.max(), m)
    _, own = T.ENC[enc][0](B, m)
    ok = (np.abs(X.sum(1) - 1).sum(1) == 0) & (np.abs(X.sum(2) - 1).sum(1) == 0) & (np.abs(X).max((1, 2)) <= 1) & (np.atleast_1d(own) == 0)
    L = T.tour_len(D, X)
    return dict(E=E, ok=ok, val=L, n=nb, kind='full')

def tsp_sub(enc, D, Arel):
    m = len(D) - 1
    if enc == 'perm':
        S = list(itertools.permutations(range(m)))
        idx = {p: i for i, p in enumerate(S)}; H = np.zeros((len(S), len(S)))
        for p in S:
            for i, j in itertools.combinations(range(m), 2):
                q = list(p); q[i], q[j] = q[j], q[i]; H[idx[p], idx[tuple(q)]] = 1
        X = np.array([[[1.0 if p[pos] == c else 0.0 for c in range(m)] for pos in range(m)] for p in S])
        L = T.tour_len(D, X); return dict(E=L, ok=np.ones(len(S), bool), val=L, H=H, n=m * m, kind='sub')
    # xy: each position picks a city (m^m states), XY ring per position, columns penalized
    S = list(itertools.product(range(m), repeat=m)); idx = {p: i for i, p in enumerate(S)}
    H = np.zeros((len(S), len(S)))
    for p in S:
        for pos in range(m):
            for dlt in (1, -1):
                q = list(p); q[pos] = (q[pos] + dlt) % m; H[idx[p], idx[tuple(q)]] = 1
    X = np.array([[[1.0 if p[pos] == c else 0.0 for c in range(m)] for pos in range(m)] for p in S])
    L = T.tour_len(D, X); col = ((X.sum(1) - 1) ** 2).sum(1)
    return dict(E=L + Arel * D.max() * col, ok=col == 0, val=L, H=(H > 0).astype(float), n=m * m, kind='sub')

def gap_inst(s):
    return G.gen(np.random.default_rng(400000 + s), 5, 3)

def gap_penalized(enc, I, A, k=0.3):
    c, Apen, l1, l2 = G.params(I, A, k); J, M, w, cap = I['J'], I['M'], I['w'].astype(float), I['cap'].astype(float)
    kb = math.ceil(math.log2(M)); nb = J * M if enc == 'onehot' else (J * (M - 1) if enc == 'dw' else J * kb)
    B = allbits(nb); R = len(B); own = np.zeros(R)
    if enc == 'onehot': X = B.reshape(R, J, M)
    elif enc == 'dw':
        d = B.reshape(R, J, M - 1); ext = np.concatenate([np.ones((R, J, 1)), d, np.zeros((R, J, 1))], 2)
        X = ext[:, :, :-1] - ext[:, :, 1:]; own = 3.0 * (d[:, :, 1:] * (1 - d[:, :, :-1])).sum((1, 2))
    else:
        v = (B.reshape(R, J, kb) * (1 << np.arange(kb))).sum(-1).astype(int)
        X = (v[..., None] == np.arange(M)).astype(float); own = (v >= M).sum(-1).astype(float)
    load = (X * w[None, :, None]).sum(1); h = cap[None] - load
    E = (X * c[None]).sum((1, 2)) + (-l1 * h + l2 * h * h).sum(1) + Apen * own
    if enc == 'onehot': E += Apen * ((X.sum(2) - 1) ** 2).sum(1)
    ok = (np.abs(X.sum(2) - 1).sum(1) == 0) & (np.abs(X).max((1, 2)) <= 1) & (own == 0) & (load <= cap[None] + 1e-9).all(1)
    return dict(E=E, ok=ok, val=(X * I['cost'][None]).sum((1, 2)), n=nb, kind='full')

def gap_sub(enc, I, A, k=0.3):
    c, Apen, l1, l2 = G.params(I, A, k); J, M, w, cap = I['J'], I['M'], I['w'].astype(float), I['cap'].astype(float)
    S = np.array(list(itertools.product(range(M), repeat=J)))
    load = np.stack([(w[None] * (S == m)).sum(1) for m in range(M)], 1); feas = (load <= cap[None]).all(1)
    val = I['cost'][np.arange(J)[None], S].sum(1).astype(float)
    if enc == 'hard': S, load, val = S[feas], load[feas], val[feas]; feas = feas[feas]
    idx = {tuple(a): i for i, a in enumerate(S)}; H = np.zeros((len(S), len(S)))
    for a in S:
        for j in range(J):
            for m in range(M):
                if m != a[j]:
                    b = a.copy(); b[j] = m; t = tuple(b)
                    if t in idx: H[idx[tuple(a)], idx[t]] = 1
    h = cap[None] - load
    E = val - I['cost'].min(1).sum() + (0 if enc == 'hard' else (-l1 * h + l2 * h * h).sum(1))
    return dict(E=E, ok=feas, val=val, H=H, n=J * M, kind='sub')

# ------------------------- QAOA -------------------------
def make_sim(prob):
    """Returns state(x) and f(x) -> (<E>, exact gradient by the adjoint method)."""
    E = prob['E']; En = (E - E.min()) / (E.std() + 1e-12)
    if prob['kind'] == 'full':
        n = prob['n']; N = 2 ** n; psi0 = np.full(N, 2 ** (-n / 2), complex)
        def mixer(psi, b):
            c, s = math.cos(b), -1j * math.sin(b)
            for q in range(n):
                v = psi.reshape(2 ** (n - q - 1), 2, 2 ** q)
                a0 = v[:, 0, :].copy(); a1 = v[:, 1, :]
                v[:, 0, :] = c * a0 + s * a1; v[:, 1, :] = s * a0 + c * a1
            return psi
        def Bop(psi):
            out = np.zeros_like(psi)
            for q in range(n):
                v = psi.reshape(2 ** (n - q - 1), 2, 2 ** q); o = out.reshape(2 ** (n - q - 1), 2, 2 ** q)
                o[:, 0, :] += v[:, 1, :]; o[:, 1, :] += v[:, 0, :]
            return out
    else:
        H = prob['H']; lam, V = np.linalg.eigh(H); N = len(E); psi0 = np.full(N, N ** -0.5, complex)
        def mixer(psi, b): return V @ (np.exp(-1j * b * lam) * (V.T @ psi))
        def Bop(psi): return H @ psi
    def state(x):
        p = len(x) // 2; psi = psi0.copy()
        for l in range(p):
            psi = np.exp(-1j * x[l] * En) * psi; psi = mixer(psi, x[p + l])
        return psi
    def f(x):
        p = len(x) // 2; psi = psi0.copy(); phis, psis = [], []
        for l in range(p):
            psi = np.exp(-1j * x[l] * En) * psi; phis.append(psi.copy())
            psi = mixer(psi, x[p + l]); psis.append(psi.copy())
        lamb = En * psi; val = float(np.real(np.vdot(psi, lamb))); g = np.zeros(2 * p)
        for l in range(p - 1, -1, -1):
            g[p + l] = 2 * np.real(np.vdot(lamb, -1j * Bop(psis[l])))
            lamb = mixer(lamb, -x[p + l])
            g[l] = 2 * np.real(np.vdot(lamb, -1j * En * phis[l]))
            lamb = np.exp(1j * x[l] * En) * lamb
        return val, g
    return state, f

def run_qaoa(prob, P=5, restarts=2, seed=0):
    state, f = make_sim(prob); rng = np.random.default_rng(seed)
    opt = prob['val'][prob['ok']].min(); good = prob['ok'] & (prob['val'] <= opt + 1e-9)
    out = []; prev = None
    for p in range(1, P + 1):
        starts = []
        if prev is not None:  # interpolation (INTERP)
            g, b = prev[:p - 1], prev[p - 1:]
            gi = np.interp(np.linspace(0, 1, p), np.linspace(0, 1, p - 1), g) if p > 2 else np.repeat(g, 2)[:p]
            bi = np.interp(np.linspace(0, 1, p), np.linspace(0, 1, p - 1), b) if p > 2 else np.repeat(b, 2)[:p]
            starts.append(np.concatenate([gi, bi]))
        while len(starts) < restarts: starts.append(np.concatenate([rng.uniform(0, 1.5, p), rng.uniform(0, 1.0, p)]))
        best = None
        for x0 in starts:
            r = minimize(f, x0, jac=True, method='L-BFGS-B', options=dict(maxiter=300))
            if best is None or r.fun < best.fun: best = r
        prev = best.x; pr = np.abs(state(best.x)) ** 2
        out.append(dict(p=p, p_opt=float(pr[good].sum()), p_feas=float(pr[prob['ok']].sum()), E=float(best.fun)))
    return out

def job(a):
    fam, s, enc, A = a; t = time.time()
    if fam == 'tsp':
        D = tsp_inst(s); prob = tsp_penalized(enc, D, A) if enc in ('onehot', 'dw', 'binary') else tsp_sub(enc, D, A)
    else:
        I = gap_inst(s); prob = gap_penalized(enc, I, A) if enc in ('onehot', 'dw', 'binary') else gap_sub(enc, I, A)
    res = run_qaoa(prob, seed=s)
    return dict(fam=fam, seed=s, enc=enc, A=A, n=prob['n'], dim=len(prob['E']), rand_opt=float((prob['ok'] & (prob['val'] <= prob['val'][prob['ok']].min() + 1e-9)).sum() / len(prob['E'])),
                layers=res, secs=time.time() - t)

if __name__ == '__main__':
    NI = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    jobs = []
    for s in range(NI):
        for A in (0.5, 1.0):
            for enc in ('onehot', 'dw', 'binary', 'xy'): jobs.append(('tsp', s, enc, A))
            for enc in ('onehot', 'dw', 'binary'): jobs.append(('gap', s, enc, A))
        jobs.append(('tsp', s, 'perm', 0.0))
        for A in (0.5, 1.0): jobs.append(('gap', s, 'xy', A))
        jobs.append(('gap', s, 'hard', 0.5))
    jobs.sort(key=lambda j: -(16 if j[2] == 'onehot' else 12))
    res = []
    with Pool(4) as pool:
        for r in pool.imap_unordered(job, jobs):
            res.append(r)
            if len(res) % 20 == 0: print(len(res), '/', len(jobs), flush=True)
            json.dump(res, open('results/qaoa_sim_results.json', 'w'))
    print('done')
