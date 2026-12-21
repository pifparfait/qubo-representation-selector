"""Section-wise Pauli twirling for ISA circuits {cz, rz, sx, x} with barriers (copy of src/mitigation/twirl.py, no dependencies)."""
import itertools, numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Pauli
def _table():
    T = {}; cz = QuantumCircuit(2); cz.cz(0, 1); U = Operator(cz).data
    for a, b in itertools.product('IXYZ', repeat=2):
        M = U @ Pauli(b + a).to_matrix() @ U.conj().T
        for c, d in itertools.product('IXYZ', repeat=2):
            if abs(abs(np.trace(Pauli(d + c).to_matrix().conj().T @ M) / 4) - 1) < 1e-9: T[(a, b)] = (c, d); break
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
