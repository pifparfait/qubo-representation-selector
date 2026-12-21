"""Run the QAOA circuits (p=1) in this folder on IBM hardware.
Credentials: uses the saved account (QiskitRuntimeService()); otherwise reads the IBM_TOKEN environment variable. The key is never printed or copied.
Usage: python ibm_run.py   -> writes hw_counts.json in this folder."""
import glob, json, os, sys
from qiskit import qasm2, transpile
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
here = os.path.dirname(os.path.abspath(__file__))

def token():
    t = os.environ.get('IBM_TOKEN')
    if not t: sys.exit('Set IBM_TOKEN or save an account with QiskitRuntimeService.save_account()')
    return t

try:
    svc = QiskitRuntimeService()
    print('saved account', flush=True)
except Exception:
    svc = QiskitRuntimeService(channel='ibm_quantum_platform', token=token())
    print('account from IBM_TOKEN', flush=True)
be = svc.least_busy(operational=True, simulator=False, min_num_qubits=20)
print('backend:', be.name, flush=True)
names = sorted(os.path.basename(p)[:-5] for p in glob.glob(f'{here}/*.qasm'))
circs = [transpile(qasm2.load(f'{here}/{n}.qasm', custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS), be,
                   optimization_level=3, seed_transpiler=1) for n in names]
twoq = {n: sum(v for k, v in c.count_ops().items() if k in ('cz', 'ecr', 'cx')) for n, c in zip(names, circs)}
for n in names: print(n, '2q gates:', twoq[n], flush=True)
job = SamplerV2(mode=be).run(circs, shots=2000)
print('job id:', job.job_id(), flush=True)
res = job.result()
out = {n: res[i].data.c.get_counts() for i, n in enumerate(names)}
json.dump(dict(backend=be.name, job_id=job.job_id(), twoq=twoq, counts=out), open(f'{here}/hw_counts.json', 'w'))
print('done:', len(out), 'circuits')
