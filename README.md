# qubo-representation-selector

Code and data for a study of problem representations and error mitigation in constrained quantum optimization (manuscript in preparation).

The project compares ways of encoding constrained combinatorial problems for quantum and quantum-inspired solvers: one-hot QUBO with penalties, domain-wall, binary (HUBO), penalty-free surjective codes (Lehmer), and native constraint-preserving representations (XY and permutation mixers, decoders, hard constraints). The comparison covers six problem families, simulated annealing, exact and noisy QAOA, and runs on IBM's `ibm_fez`. The main hardware finding is that default Pauli gate twirling degrades QAOA with constraint-preserving mixers.

## Layout

| Path | Contents |
| --- | --- |
| `src/` | Encodings, simulated annealing (numba), QAOA simulation, noise models, embedding counts |
| `src/qoblib/` | Experiments on QOBLIB families (MIS, CVRP, knapsack) and the frozen selection rule (`RULE.md`) |
| `src/vs2612/` | Comparison with arXiv:2612.19771 (selector on their data, Lehmer and surjective QAOA) |
| `src/mitigation/` | Mechanism simulations and the section-wise Pauli twirl (`twirl.py`) |
| `src/early/` | Earlier exploratory work (lattice reformulation of market split, evolutionary compiler) |
| `hardware/` | Scripts that submitted each IBM batch |
| `data/hardware/` | Raw IBM counts for all five batches, submitted OpenQASM circuits, metadata, logs |
| `data/simulation/` | Per-instance results of all classical and simulated experiments |
| `data/MANIFEST.sha256` | SHA-256 of every data file |
| `scripts/make_figs.py` | Regenerates the result figures from `data/` into `figs/` |

## Hardware runs

IBM Quantum job ids are listed in `data/README.md`. The run scripts use a saved Qiskit Runtime account (`QiskitRuntimeService.save_account`) or the `IBM_TOKEN` environment variable. No credentials are stored in this repository.

To re-run a batch, copy the `.qasm` and `meta.json` files from the matching `data/hardware/<batch>/` folder next to its script in `hardware/` and run the script.

## Reproducing results

```bash
pip install -r requirements.txt
python scripts/make_figs.py                  # regenerates the figures from data/
```

Experiment scripts read and write their outputs under `results/` (relative to the directory they are run from); the published outputs are in `data/simulation/representations/`. Scripts that use QOBLIB expect a clone in `external/QOBLIB`. Simulated annealing and QAOA results are reproducible from the fixed seeds in each script; QOBLIB instances come from github.com/ZIB-AOPT/QOBLIB at the commit given in `data/README.md`.

## License

Code: MIT (see `LICENSE`). Data: CC BY 4.0.
