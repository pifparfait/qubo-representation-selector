import numpy as np
from ms_core import quad_from_rows
# P0 standard: sum_i (a_i x - b_i)^2
def P0(I): return quad_from_rows(I['A'], I['b'], I['n'])
# P1 row-normalised: each row divided by its norm (equal pull from each constraint)
def P1(I):
    s = np.linalg.norm(I['A'], axis=1); return quad_from_rows(I['A']/s[:, None], I['b']/s, I['n'])
# P2 spin-centred: x = (1+s)/2 ; b = sum(a)/2 so rhs in spin form is 0 -> same QUBO, just check (control)
# P3 surrogate mixing: add random +-1 combinations of the normalised rows (extra aggregate constraints)
def P3(I, k=None, seed=0):
    rng = np.random.default_rng(seed); s = np.linalg.norm(I['A'], axis=1)
    R = I['A']/s[:, None]; r = I['b']/s; m = I['m']; k = k or m
    C = rng.choice([-1, 1], size=(k, m)) / np.sqrt(m)
    return quad_from_rows(np.vstack([R, C @ R]), np.concatenate([r, C @ r]), I['n'])
# P4 orthogonalised rows (QR): same feasible set, decorrelated penalties
def P4(I):
    A = I['A'].astype(float); b = I['b'].astype(float)
    Qm, Rm = np.linalg.qr(A.T)          # A = Rm^T Qm^T  -> rows of Qm^T orthonormal
    T = np.linalg.inv(Rm.T)             # T A = Qm^T
    return quad_from_rows(T @ A, T @ b, I['n'])
