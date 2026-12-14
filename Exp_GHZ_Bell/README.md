# Logical GHZ and Bell states

Preparation and entanglement certification of the three-logical-qubit GHZ state (`Trans(H)|+000⟩_L` on Lq2–Lq4) and two-logical-qubit Bell state (`Trans(H)|000+⟩_L` on Lq1, Lq2) on the [[18,4,4]] BB code (**Fig. 5**): physical initialization → 1 QEC cycle → `Trans(H)` → immediate readout of all data qubits in the X or Z basis (`Exp_data/`).

## Key files

- `main_decoding.ipynb`: decodes all four datasets (`GHZ_{X,Z}`, `Bell_H_{X,Z}`) via the exact maximum-likelihood DEM lookup table and computes logical stabilizer expectation values and decoded state-fidelity bounds $p_X + p_Z - 1 \le F \le \min(p_X, p_Z)$ (`python decode_experiment.py` and `python analyze_states.py` -> `decoding_results/`).
- `main_detection.ipynb`: compares detector firing probabilities with the calibrated noise model (`python analyze_detection.py` -> `detection_results/`).
