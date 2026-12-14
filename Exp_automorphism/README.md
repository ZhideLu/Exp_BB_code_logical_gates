# Auto(x) and Auto(x²): shift-automorphism gate benchmark

Benchmark of the shift-automorphism logical gates Auto(x) and Auto(x²) on the [[18,4,4]] BB code (**Fig. 4a,b,d,e**): each logical Z- or X-basis input state **s** = (s1, s2, s3, s4) (16 states per basis; `b` in raw filenames `autox_b{s}_prep{Z|X}.mat`, `autox2_b{s}_prep{Z|X}.mat`) → 1 QEC cycle → check-qubit readout → Auto(x) or Auto(x²) (length-2 SWAP walk between data and check qubits, including check qubit `X6` as a SWAP station) → readout of all data qubits in the input basis (`Exp_data/`). Per-input success probabilities $p_\mu(\mathbf{s})$ are normalized against `../Exp_reference` to obtain $F_\mu(\mathbf{s}) = p_\mu(\mathbf{s}) / p_{\mathrm{ref},\mu}(\mathbf{s})$, their 32-input average $F_{\mathrm{g}}$, and the per-logical-qubit error $\epsilon_{\mathrm{g}} = 1 - F_{\mathrm{g}}^{1/4}$.

## Key files

- `main_decoding.ipynb`: decodes all four datasets (`auto_x_{Z,X}`, `auto_x2_{Z,X}`) via the exact maximum-likelihood DEM lookup table and computes reference-normalized fidelities (`python decode_experiment.py` and `python analyze_fidelity.py` -> `decoding_results/`).
- `main_detection.ipynb`: compares detector firing probabilities with the reference and the calibrated noise model (`python analyze_detection.py` -> `detection_results/`).
