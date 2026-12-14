# Exp_BB_code_logical_gates

In our work **Demonstration of low-overhead logical operations on a bivariate bicycle code**, we use a 36-qubit superconducting quantum processor with long-range couplers to demonstrate three families of logical gates on a distance-4 [[18,4,4]] bivariate bicycle (BB) code encoding four logical qubits: six transversal logical Clifford operations, shift automorphisms, and the fold-Hadamard (fold-H) gate.

We achieve a memory error rate of 5.83% per logical qubit per cycle ((5.73 ± 0.07)% in the Z basis and (5.93 ± 0.18)% in the X basis). Using logical interleaved randomized benchmarking, we find that transversal Clifford gates introduce an additional error of 1.17% per logical qubit per gate. The shift automorphisms and fold-H gate yield an average effective error rate of 6.69% per logical qubit per gate. Using these logical gates, we prepare logical Greenberger–Horne–Zeilinger (GHZ) and Bell states and certify their entanglement.

Here, we provide the codes for experimental data analysis and circuit-level Pauli simulation, together with the experimental data, decoded results, simulation results, and figure-generation scripts.

## The numerical simulations are built with 
* [Python](https://www.python.org/) - Version 3.11–3.13;
* [Stim](https://github.com/quantumlib/Stim) - Version 1.15–1.16, a tool for high-performance simulation and analysis of quantum error correction circuits;
* [Relay-BP](https://github.com/trmue/relay) - Version 0.2.2, a relay belief propagation decoder for quantum LDPC codes;
* [python-mip](https://github.com/coin-or/python-mip) - Version 1.17, used as an exact minimum-weight MIP decoding fallback on non-converged shots;
* [NumPy](https://numpy.org/), [SciPy](https://scipy.org/), and [Matplotlib](https://matplotlib.org/), for data processing, fitting, and plotting.

```bash
pip install numpy scipy matplotlib stim "relay-bp[stim]" mip
```

To run the main-text figure generation and PDF inspection scripts in `figures/scripts/`, also install:
```bash
pip install fonttools openpyxl pypdf pdfplumber Pillow python-pptx lxml
```

## Key folders/files and descriptions
- `LG_BB_codes.py`  
  Core [[18,4,4]] BB code definitions, circuit-level noise model, circuit builder for all experiments, detector error models (DEMs), and helper utilities.

- `exp_pipeline.py` & `bb_cascade_decoder.py`  
  Shared data preprocessing, Relay-BP + MIP cascade decoder, and exact maximum-likelihood lookup-table decoder.

- `gate_benchmark.py` & `detection_utils.py`  
  Shared fidelity and detection-probability analysis utilities for the single-cycle gate and entangled-state experiments.

- `check_circuits.py`  
  Self-test verifying all circuit constructions, logical actions, noiseless syndromes, and circuit distances (`python check_circuits.py`).

- `Experiment_params/` (`gate_readout_error.xlsx` & `experiment setup.md`)  
  Calibrated physical error rates and experimental setup parameters used for decoding and simulation.

- `Exp_memory/`  
  **Experimental data (`Exp_data/`), decoding (`Exp_results/`), circuit-level Pauli simulation (`Pauli_simulation/`), and logical error budget (`Error_budget/`) for the [[18,4,4]] logical memory.**

- `Exp_transversal/`  
  **Experimental data, random Clifford sequences (`rand_sequence/`), decoding, and analysis for transversal-gate interleaved randomized benchmarking (IRB) and its M-, Z-, and X-references.**

- `Exp_reference/`, `Exp_automorphism/`, `Exp_fold/`  
  **Experimental data, decoding, and fidelity analysis for the reference, shift-automorphism (Auto(x), Auto(x²)), and fold-H gate benchmarks.**

- `Exp_GHZ_Bell/`  
  **Experimental data, decoding, and stabilizer/fidelity-bound analysis for the logical GHZ and Bell states.**

- `figures/`  
  Figure-generation scripts (`figures/scripts/`) and main-text figure PDFs (see `figures/README.md`).

## Reproducing experimental results
To reproduce the experimental decoding and analysis results, run:
- `Exp_memory/main.ipynb`  
  Decodes the Z- and X-basis memory experiments (**Fig. 2a–d**).
- `Exp_transversal/main_decoding.ipynb`  
  Decodes transversal-gate IRB and its Z-, X-, and M-references (**Fig. 3b,c**).
- `Exp_reference/main_decoding.ipynb`  
  Decodes the gate-benchmark reference (run before `Exp_automorphism` and `Exp_fold`).
- `Exp_automorphism/main_decoding.ipynb` and `Exp_fold/main_decoding.ipynb`  
  Decode and analyze Auto(x), Auto(x²), and fold-H (**Fig. 4d–f**).
- `Exp_GHZ_Bell/main_decoding.ipynb`  
  Decodes and analyzes the logical GHZ and Bell states (**Fig. 5a–c**).

We note that multi-cycle decoding (`Exp_memory` and `Exp_transversal`) uses Relay-BP with an MIP fallback and saves checkpoints automatically (precomputed results are included in each folder). Single-cycle experiments (`Exp_reference`, `Exp_automorphism`, `Exp_fold`, `Exp_GHZ_Bell`) use an exact maximum-likelihood lookup table and complete within seconds.

## Pauli simulation and error budget
To simulate the memory experiment using the circuit-level Pauli noise model, run:
- `Exp_memory/Pauli_simulation/run_Pauli_sim.ipynb`

This notebook generates simulated raw data (`Sim_data/`) and decodes them (`Sim_results/`) to produce the simulation results in:
- **Fig. 2a–d**

To conduct the logical error budget analysis, run:
- `Exp_memory/Error_budget/main.ipynb`

This notebook removes each physical error source in turn and produces the results in:
- **Fig. 2e**
