# Each "program" = a compiler family: f(I, *consts) -> BQM. Constants are tuned on train.
# Lineage written as an LLM-style proposer would.
import numpy as np
from core import new, onehot, objective, cap_slack, cap_unbal

def feats(I):
    cs = float(I['cost'].max()); wm = float(I['w'].mean())
    hstar = float(I['cap'].sum() - I['w'].sum()) / I['M']        # expected slack per machine
    spread = (I['cost'].max(1) - I['cost'].min(1)).astype(float)  # per-job cost spread
    return cs, wm, hstar, spread

# --- references (well tuned per family) ---
def B1_slack(I, A, lam):
    cs, *_ = feats(I); b = new(); objective(b, I); onehot(b, I, A*cs)
    for m in range(I['M']): cap_slack(b, I, m, lam*cs)
    return b
def B2_unbal(I, A, l1, l2):
    cs, *_ = feats(I); b = new(); objective(b, I); onehot(b, I, A*cs)
    for m in range(I['M']): cap_unbal(b, I, m, l1*cs, l2*cs)
    return b

# --- generation 1: three independent mutations of B2 ---
def G1_shift(I, A, l1, l2):          # subtract per-job min cost (constant under one-hot)
    cs, *_ = feats(I); b = new(); objective(b, I, shift=True); onehot(b, I, A*cs)
    for m in range(I['M']): cap_unbal(b, I, m, l1*cs, l2*cs)
    return b
def G1_wnorm(I, A, l1, l2):          # penalty measured in units of a typical job weight
    cs, wm, *_ = feats(I); b = new(); objective(b, I); onehot(b, I, A*cs)
    for m in range(I['M']): cap_unbal(b, I, m, l1*cs/wm, l2*cs/wm**2)
    return b
def G1_Ajob(I, d, l1, l2):           # per-job one-hot weight = its own cost spread + margin
    cs, wm, hs, sp = feats(I); b = new(); objective(b, I); onehot(b, I, sp + d*cs)
    for m in range(I['M']): cap_unbal(b, I, m, l1*cs, l2*cs)
    return b

# --- generation 2: slack-centred unbalanced penalty (vertex of -l1 h + l2 h^2 at the expected slack) ---
def G2_centred(I, A, k):
    cs, wm, hs, sp = feats(I); b = new(); objective(b, I, shift=True); onehot(b, I, A*cs)
    l2 = k*cs/wm**2; l1 = 2*l2*max(hs, 0.5)
    for m in range(I['M']): cap_unbal(b, I, m, l1, l2)
    return b

# --- generation 3: combine centred penalty + per-job one-hot from shifted spread ---
def G3_full(I, d, k):
    cs, wm, hs, sp = feats(I); b = new(); objective(b, I, shift=True); onehot(b, I, sp + d*cs)
    l2 = k*cs/wm**2; l1 = 2*l2*max(hs, 0.5)
    for m in range(I['M']): cap_unbal(b, I, m, l1, l2)
    return b

GRIDS = {
 'B1_slack':   [(A, l) for A in (0.5, 1, 2) for l in (0.003, 0.01, 0.03, 0.1, 0.3, 1)],
 'B2_unbal':   [(A, a, c) for A in (0.5, 1, 2) for a in (0.03, 0.1, 0.3, 1) for c in (0.003, 0.01, 0.03, 0.1)],
 'G1_shift':   [(A, a, c) for A in (0.5, 1, 2) for a in (0.03, 0.1, 0.3, 1) for c in (0.003, 0.01, 0.03, 0.1)],
 'G1_wnorm':   [(A, a, c) for A in (0.5, 1, 2) for a in (0.1, 0.3, 1, 3) for c in (0.03, 0.1, 0.3, 1)],
 'G1_Ajob':    [(d, a, c) for d in (0.05, 0.2, 0.5) for a in (0.03, 0.1, 0.3, 1) for c in (0.003, 0.01, 0.03, 0.1)],
 'G2_centred': [(A, k) for A in (0.5, 1, 2) for k in (0.03, 0.1, 0.3, 1, 3)],
 'G3_full':    [(d, k) for d in (0.05, 0.2, 0.5) for k in (0.03, 0.1, 0.3, 1, 3)],
}

# --- generation 4 (after seeing gen 1-3): train set saturated at 8x3 -> train on 8x3 + 14x4.
# Combine the two partial winners (shift + weight-normalised penalties), and a softer centred penalty.
def G4_shift_wnorm(I, A, l1, l2):
    cs, wm, *_ = feats(I); b = new(); objective(b, I, shift=True); onehot(b, I, A*cs)
    for m in range(I['M']): cap_unbal(b, I, m, l1*cs/wm, l2*cs/wm**2)
    return b
def G4_centred_r(I, A, k, r):        # vertex of the penalty at r * expected slack
    cs, wm, hs, sp = feats(I); b = new(); objective(b, I, shift=True); onehot(b, I, A*cs)
    l2 = k*cs/wm**2; l1 = 2*l2*max(r*hs, 0.5)
    for m in range(I['M']): cap_unbal(b, I, m, l1, l2)
    return b
def G4_shiftscale(I, A, l1, l2):     # objective scaled to unit spread so penalties are size-free
    cs, wm, hs, sp = feats(I); s = float(np.mean(sp)) or 1.0
    b = new()
    c = (I['cost'] - I['cost'].min(1, keepdims=True)) / s
    for j in range(I['J']):
        for m in range(I['M']): b.add_linear(f'y{j}_{m}', float(c[j, m]))
    onehot(b, I, A)
    for m in range(I['M']): cap_unbal(b, I, m, l1/wm, l2/wm**2)
    return b

GRIDS.update({
 'G4_shift_wnorm': [(A, a, c) for A in (0.25, 0.5, 1) for a in (0.1, 0.3, 1, 3) for c in (0.03, 0.1, 0.3, 1)],
 'G4_centred_r':   [(A, k, r) for A in (0.5, 1) for k in (0.1, 0.3, 1) for r in (0.25, 0.5, 1, 2)],
 'G4_shiftscale':  [(A, a, c) for A in (0.5, 1, 2, 4) for a in (0.3, 1, 3) for c in (0.1, 0.3, 1, 3)],
})
