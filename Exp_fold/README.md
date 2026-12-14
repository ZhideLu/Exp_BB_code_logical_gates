# Fold-H: fold-transversal Hadamard gate benchmark

Benchmark of the fold-Hadamard (fold-H) logical gate on the [[18,4,4]] BB code (**Fig. 4c,f**): each logical Z- or X-basis input state **s** = (s1, s2, s3, s4) (16 states per basis; `b` in raw filenames `foldh_b{s}_prep{Z|X}_ro{X|Z}.mat`) → 1 QEC cycle → check-qubit readout → fold-H (length-2 SWAP walk exchanging 6 L/R data-qubit pairs via checks `{0,1,3,5,7,8}`, followed by transversal H) → readout of all data qubits in the complementary basis (`Exp_data/`). Per-input success probabilities $p_\mu(\mathbf{s})$ are normalized against `../Exp_reference` to obtain $F_\mu(\mathbf{s}) = p_\mu(\mathbf{s}) / p_{\mathrm{ref},\mu}(\mathbf{s})$, their 32-input average $F_{\mathrm{g}}$, and the per-logical-qubit error $\epsilon_{\mathrm{g}} = 1 - F_{\mathrm{g}}^{1/4}$.

## Key files

- `main_decoding.ipynb`: decodes `fold_H_Z` and `fold_H_X` via the exact maximum-likelihood DEM lookup table and computes reference-normalized fidelities (`python decode_experiment.py` and `python analyze_fidelity.py` -> `decoding_results/`).
- `main_detection.ipynb`: compares detector firing probabilities with the reference and the calibrated noise model (`python analyze_detection.py` -> `detection_results/`).
