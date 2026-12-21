# Experimental data

SHA-256 checksums of every file are listed in `MANIFEST.sha256`.

## hardware/ (IBM ibm_fez, complete samples: bitstring -> number of shots)

| Folder | Contents | Job ids |
| --- | --- | --- |
| batch1_unmitigated | 18 circuits x 2000 shots, p=1, no mitigation | see `job_id.txt` |
| lehmer_vs2612 | Surjective codes (Lehmer TSP, surjective GAP) | see `job_id.txt` |
| batch2_mitigation | 36 circuits, no mitigation vs gate/measurement twirling + DD | see `job_ids.txt` |
| batch3_ablation | 4 jobs: plain / gate twirling / measurement twirling / DD | dck7q0ss3rfc73bbu03g, dck7r763bgfs73dq0nh0, dck7rchkg2os73elv2fg, dck7rfss3rfc73bbu1j0 |
| batch4_twirling | 18 circuits x 5 twirling configurations x 4000 shots | dck8e0pkg2os73elvobg, dck8eh1kg2os73elvp40, dck8f163bgfs73dq1eq0, dck8fccs3rfc73bbuoa0, dck8h1m3bgfs73dq1hsg |

Each folder contains the submitted OpenQASM circuits, `meta.json` (instance, encoding, optimum, decoding data), the run log and a summary.

## simulation/

Per-instance and per-seed results of simulated annealing, ideal and noisy QAOA, the rule validation and the large-scale tests, as written by the scripts in `src/`. Running the scripts with the same seeds reproduces the individual samples.

| Folder | Produced by |
| --- | --- |
| representations | `src/` (main study) |
| formulations | `src/early/formulations` (lattice reformulation of market split) |
| evolutionary-compiler | `src/early/evolutionary-compiler` |
| use-cases | `src/early/use-cases` |

## External instances

- QOBLIB: github.com/ZIB-AOPT/QOBLIB, commit 55384509a610f040bea517a6c16079ce5c4edf0d (folders 01-marketsplit, 03-birkhoff, 07-independentset, 09-routing). Scripts expect it in `external/QOBLIB`.
- Pricing data of arXiv:2612.19771: github.com/alpha7en/quantum_pricing_compilation, commit 14b6539c175cdc13f3387d4231520df8e42a1c22.
