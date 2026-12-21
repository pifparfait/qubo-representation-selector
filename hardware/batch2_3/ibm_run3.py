"""Hardware ablation: which part of the mitigation degrades XY? Same circuits as batch 2 (TSP-XY, GAP-XY, TSP-binary,
seeds 0-2), four configurations on the same backend: nothing, gate twirling only, measurement twirling only,
dynamical decoupling only. Key: saved account; never printed. Writes hw_counts3.json."""
import json, os
from qiskit import qasm2, transpile
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
here = os.path.dirname(os.path.abspath(__file__))
svc = QiskitRuntimeService()
be = svc.backend('ibm_fez'); print('backend:', be.name, flush=True)
names = [f'{c}_s{s}' for c in ('tsp_xy', 'gap_xy', 'tsp_binary') for s in range(3)]
circs = [transpile(qasm2.load(f'{here}/{n}.qasm', custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS), be, optimization_level=3, seed_transpiler=1) for n in names]
out = dict(backend=be.name)
for lab in ('plain', 'twirl_gates', 'twirl_meas', 'dd'):
    s = SamplerV2(mode=be)
    if lab == 'twirl_gates': s.options.twirling.enable_gates = True
    if lab == 'twirl_meas': s.options.twirling.enable_measure = True
    if lab == 'dd': s.options.dynamical_decoupling.enable = True; s.options.dynamical_decoupling.sequence_type = 'XpXm'
    job = s.run(circs, shots=2000); print(lab, 'job id:', job.job_id(), flush=True)
    res = job.result(); out[lab] = dict(job_id=job.job_id(), counts={n: res[i].data.c.get_counts() for i, n in enumerate(names)})
    json.dump(out, open(f'{here}/hw_counts3.json', 'w'))
print('done')
