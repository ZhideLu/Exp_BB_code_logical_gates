# Memory experiment

Z- and X-basis logical memory on the [[18,4,4]] BB code over N = 1..6 QEC cycles (check `X6` not measured, check qubits not reset), decoded with Relay-BP and an exact minimum-weight MIP fallback on non-converged shots (300 s time limit per shot).

## Key files and folders

- `main.ipynb`: decodes and plots the Z- and X-basis experimental memory datasets (**Fig. 2a–d**).
- `exp_circuit.py`, `cascade_decoder.py`, `decode_experiment.py`, `plot_logical_error.py`: Stim circuit/DEM builder, Relay-BP + MIP decoder (`python decode_experiment.py --basis Z` / `--basis X`), and plotting utility.
- `Exp_data/` & `Exp_results/`: leakage-filtered experimental `.mat` datasets, cached syndromes (`Exp_data/syndrome/`), per-cycle decoded checkpoints, and JSON summaries.
- `Pauli_simulation/` (`run_Pauli_sim.ipynb`, `Pauli_sim.py`): 40,000-shot circuit-level Pauli simulation (`python Pauli_sim.py generate` and `python Pauli_sim.py decode`).
- `Error_budget/` (`main.ipynb`, `error_budget.py`): leave-one-out logical error budget (`python error_budget.py run` and `python error_budget.py analyze`, **Fig. 2e**).
