import numpy as np
from fpylll import IntegerMatrix, LLL
def reduce(I, N1=10, N2=10**5):
    A, b = I['A'], I['b']; m, n = A.shape
    rows = [list(np.eye(n, dtype=int)[j]) + [0] + list(N2*A[:, j]) for j in range(n)]
    rows.append([0]*n + [N1] + list(-N2*b))
    B = IntegerMatrix.from_matrix([[int(v) for v in r] for r in rows]); LLL.reduction(B)
    M = np.array([[B[i, j] for j in range(B.ncols)] for i in range(B.nrows)], dtype=np.int64)
    K, x0 = [], None
    for r in M:
        if np.any(r[n+1:] != 0): continue
        if r[n] == 0: K.append(r[:n])
        elif abs(r[n]) == N1 and x0 is None: x0 = r[:n] * np.sign(r[n])
    K = np.array(K).T
    assert K.shape[1] == n - m and x0 is not None and np.all(A @ x0 == b) and np.all(A @ K == 0)
    return x0, K
