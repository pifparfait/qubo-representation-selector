"""Our own section-wise Pauli twirling, for circuits already translated to {cz, rz, sx, x}.
Sections separated by barriers: 0 = initial state, 1 = cost, 2 = mixer (p=1), 3 = measurement.
For each CZ in the chosen sections a random Pauli P is inserted before and CZ P CZ^dagger after,
which leaves the ideal circuit unchanged. X -> x, Z -> rz(pi), Y -> x followed by rz(pi) (equal up to a global phase)."""
import itertools, numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Pauli

def _table():
    T = {}
    for a, b in itertools.product('IXYZ', repeat=2):
        P = Pauli(b + a)  # qiskit: the rightmost letter is qubit 0 -> a on q0, b on q1
        cz = QuantumCircuit(2); cz.cz(0, 1)
        Q = P.evolve(Operator(cz), frame='s') if False else None
        M = Operator(cz).data @ P.to_matrix() @ Operator(cz).data.conj().T
        for c, d in itertools.product('IXYZ', repeat=2):
            R = Pauli(d + c).to_matrix()
            ph = np.trace(R.conj().T @ M) / 4
            if abs(abs(ph) - 1) < 1e-9: T[(a, b)] = (c, d); break
    return T
TABLE = _table()

def _apply(qc, p, q):
    if p in ('X', 'Y'): qc.x(q)
    if p in ('Z', 'Y'): qc.rz(np.pi, q)

def twirl(circ, sections, rng):
    out = circ.copy_empty_like(); sec = 0
    for inst in circ.data:
        op = inst.operation; qs = inst.qubits
        if op.name == 'barrier': sec += 1; out.append(inst); continue
        if op.name == 'cz' and sec in sections:
            a, b = rng.choice(list('IXYZ')), rng.choice(list('IXYZ')); c, d = TABLE[(a, b)]
            _apply(out, a, qs[0]); _apply(out, b, qs[1]); out.append(inst); _apply(out, c, qs[0]); _apply(out, d, qs[1])
        else: out.append(inst)
    return out

def build_sections(N, prob, enc, x):
    """Like qaoa_noise.build with p=1, but with barriers between initial state | cost | mixer | measurement."""
    qc, params = N.build(prob, enc, 1); b = qc.assign_parameters(dict(zip(params, x)))
    n = prob['n']; out = QuantumCircuit(*b.qregs, *b.cregs); stage = 0
    # the circuit from N.build is: prep, cost terms (cx, rz), mixer (rx or XXPlusYY); we split by gate type
    for inst in b.data:
        name = inst.operation.name
        new = 0 if name in ('h', 'state_preparation', 'x') and stage == 0 else (1 if name in ('cx', 'rz') else (2 if name in ('rx', 'xx_plus_yy') else stage))
        while stage < new: out.barrier(); stage += 1
        out.append(inst)
    while stage < 3: out.barrier(); stage += 1
    out.measure(range(n), range(n)); return out
