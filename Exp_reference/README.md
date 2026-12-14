# Reference of the gate benchmark

Gate-free reference for the single-cycle logical gate benchmark (**Fig. 4d–f**): each logical Z- or X-basis input state **s** = (s1, s2, s3, s4) (16 states per basis; denoted `b` in raw filenames `ref_b{s}_prep{Z|X}.mat`) → 1 QEC cycle → check-qubit readout → immediate readout of all data qubits in the input basis (`Exp_data/`). `Exp_automorphism` and `Exp_fold` normalize their per-input success probabilities against these reference probabilities $p_{\mathrm{ref},\mu}(\mathbf{s})$.

## Key files

- `main_decoding.ipynb`: decodes `ref_Z` and `ref_X` with the exact maximum-likelihood DEM lookup table and computes per-input reference probabilities (`python decode_experiment.py` and `python analyze_fidelity.py` -> `decoding_results/`).
- `main_detection.ipynb`: computes and plots detector firing probabilities (`python analyze_detection.py` -> `detection_results/`).
