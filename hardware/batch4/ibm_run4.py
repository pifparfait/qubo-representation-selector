"""Extended ablation + fix on ibm_fez. 18 circuits (TSP-XY, GAP-XY, TSP-binary; instances 0-5) with barriers per section.
Configurations: plain (nothing), ibm (IBM gate twirling), total / cost / mixer (our twirling in those
sections, 16 randomizations x 250 shots). 4000 shots per circuit and configuration. Saved account; the key is never printed."""
import json, os, numpy as np
from qiskit import qasm2, transpile
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import Optimize1qGatesDecomposition
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
import twirl_hw as TW
here = os.path.dirname(os.path.abspath(__file__))
svc = QiskitRuntimeService(); be = svc.backend('ibm_fez'); print('backend:', be.name, flush=True)
try: print('usage:', svc.usage(), flush=True)
except Exception as e: print('usage not available', flush=True)
names = sorted(f[:-5] for f in os.listdir(here) if f.endswith('.qasm'))
base = {n: transpile(qasm2.load(f'{here}/{n}.qasm', custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS), be, optimization_level=3, seed_transpiler=1) for n in names}
pm = PassManager([Optimize1qGatesDecomposition(basis=['rz', 'sx', 'x'])])
CONF = {'plain': None, 'ibm': 'ibm', 'total': {0, 1, 2}, 'cost': {1}, 'mixer': {2}}
out = dict(backend=be.name, twoq={n: base[n].count_ops().get('cz', 0) for n in names})
for lab, sec in CONF.items():
    s = SamplerV2(mode=be)
    if sec == 'ibm': s.options.twirling.enable_gates = True
    if sec is None or sec == 'ibm': pubs = [(base[n],) for n in names]; job = s.run(pubs, shots=4000); keys = names
    else:
        rng = np.random.default_rng(7); pubs = []; keys = []
        for n in names:
            for k in range(16): pubs.append((pm.run(TW.twirl(base[n], sec, rng)),)); keys.append(n)
        job = s.run(pubs, shots=250)
    print(lab, 'job id:', job.job_id(), flush=True); res = job.result(); counts = {}
    for i, n in enumerate(keys):
        d = counts.setdefault(n, {})
        for k, v in res[i].data.c.get_counts().items(): d[k] = d.get(k, 0) + v
    out[lab] = dict(job_id=job.job_id(), counts=counts); json.dump(out, open(f'{here}/hw_counts4.json', 'w'))
print('done')
