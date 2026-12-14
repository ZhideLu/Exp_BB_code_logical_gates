# Transversal gates: interleaved randomized benchmarking (IRB)

Interleaved randomized benchmarking (IRB) over the 24 transversal single-qubit Cliffords (`Exp_data/a/`, m = 1..5 steps, 20 random sequences per m), together with the M-reference (`Exp_data/b/`, `M_memory`) and Z- and X-references (`Exp_data/c/`, `memory_Z`, `memory_X`) on the [[18,4,4]] BB code (**Fig. 3**).

## Key files and folders

- `main_decoding.ipynb`: runs decoding and both logical analyses (`python decode_experiment.py`, `python analyze_logical.py`, `python analyze_rb.py` -> `decoding_results/`).
- `main_detection.ipynb`: computes and plots detector firing probabilities against the Z-memory reference and the calibrated noise model (`python analyze_detection.py` -> `detection_results/`).
- `experiments.py`: dataset definitions, Stim circuits (`../LG_BB_codes.py`), and syndrome-based IRB sequence label verification.
- `rand_sequence/`: fixed-seed (`20261019`) random Clifford IRB sequences (`rb_sequences.json`, `rb_sequences.csv`, `cliffords.csv`, `generate_sequences.py`).
