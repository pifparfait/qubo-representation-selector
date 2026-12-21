"""Batch 2: runs the circuits in this folder twice on the same IBM backend: without mitigation and with
gate and measurement twirling + dynamical decoupling. Uses the saved account (or the IBM_TOKEN environment variable);
the key is never printed. Writes hw_counts2.json."""
import glob, json, os, sys
from qiskit import qasm2, transpile
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
here = os.path.dirname(os.path.abspath(__file__)); 
def token():
    t = os.environ.get('IBM_TOKEN')
    if not t: sys.exit('Set IBM_TOKEN or save an account with QiskitRuntimeService.save_account()')
    return t
try: svc = QiskitRuntimeService()
except Exception: svc = QiskitRuntimeService(channel='ibm_quantum_platform', token=token())
be = svc.backend('ibm_fez') if any(b.name == 'ibm_fez' for b in svc.backends()) else svc.least_busy(operational=True, simulator=False, min_num_qubits=20)
print('backend:', be.name, flush=True)
names = sorted(os.path.basename(p)[:-5] for p in glob.glob(f'{here}/*.qasm'))
circs = [transpile(qasm2.load(f'{here}/{n}.qasm', custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS), be, optimization_level=3, seed_transpiler=1) for n in names]
twoq = {n: sum(v for k, v in c.count_ops().items() if k in ('cz', 'ecr', 'cx')) for n, c in zip(names, circs)}
out = dict(backend=be.name, twoq=twoq)
for lab in ('plain', 'mitig'):
    s = SamplerV2(mode=be)
    if lab == 'mitig':
        s.options.twirling.enable_gates = True; s.options.twirling.enable_measure = True
        s.options.dynamical_decoupling.enable = True; s.options.dynamical_decoupling.sequence_type = 'XpXm'
    job = s.run(circs, shots=2000); print(lab, 'job id:', job.job_id(), flush=True)
    res = job.result(); out[lab] = dict(job_id=job.job_id(), counts={n: res[i].data.c.get_counts() for i, n in enumerate(names)})
    json.dump(out, open(f'{here}/hw_counts2.json', 'w'))
print('done:', len(names), 'circuits x 2')
