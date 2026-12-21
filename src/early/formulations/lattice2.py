import numpy as np
from fpylll import IntegerMatrix, LLL, BKZ
def reduce(I, N1=10, N2=10**6, bkz=0):
    A, b = I['A'], I['b']; m, n = A.shape
    rows = [list(np.eye(n, dtype=int)[j]) + [0] + list(N2*A[:, j]) for j in range(n)]
    rows.append([0]*n + [N1] + list(-N2*b))
    B = IntegerMatrix.from_matrix([[int(v) for v in r] for r in rows]); LLL.reduction(B)
    if bkz: BKZ.reduction(B, BKZ.Param(block_size=bkz))
    M = np.array([[B[i, j] for j in range(B.ncols)] for i in range(B.nrows)], dtype=np.int64)
    K, x0 = [], None
    for r in M:
        if np.any(r[n+1:] != 0): continue
        if r[n] == 0: K.append(r[:n])
        elif abs(r[n]) == N1 and x0 is None: x0 = r[:n] * np.sign(r[n])
    K = np.array(K).T
    assert K.shape[1] == n - m and x0 is not None and np.all(A @ x0 == b) and np.all(A @ K == 0)
    return x0, K
def solution(I):
    p = f"external/QOBLIB/01-marketsplit/solutions/{I['name'].replace('.dat', '.opt.sol')}"
    return np.array([int(v) for v in open(p).read().split() if v in '01'][:I['n']])

def reduce_c(I, N2=10**6, bkz=0, N1=1):
    """Centred embedding: short vectors are (2x-1, N1, 0) -> solutions are themselves short."""
    A, b = I['A'], I['b']; m, n = A.shape
    rows = [list(2*np.eye(n, dtype=int)[j]) + [0] + list(N2*A[:, j]) for j in range(n)]
    rows.append([-1]*n + [N1] + list(-N2*b))
    B = IntegerMatrix.from_matrix([[int(v) for v in r] for r in rows]); LLL.reduction(B)
    if bkz: BKZ.reduction(B, BKZ.Param(block_size=bkz))
    M = np.array([[B[i, j] for j in range(B.ncols)] for i in range(B.nrows)], dtype=np.int64)
    Z = [r[:n+1] for r in M if not np.any(r[n+1:] != 0)]
    i1 = next(i for i, r in enumerate(Z) if abs(r[n]) == N1)
    y0 = Z[i1] * np.sign(Z[i1][n])
    K = [(r - r[n] * y0)[:n] // 2 for i, r in enumerate(Z) if i != i1]
    y0 = y0[:n]
    K = np.array(K).T; x0 = (y0 + 1) // 2
    assert K.shape[1] == n - m and np.all(A @ x0 == b) and np.all(A @ K == 0)
    return x0, K
