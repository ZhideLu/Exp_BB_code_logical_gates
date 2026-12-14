# Random Sequences for Transversal-Gate IRB

Shared by experiment and simulation: m = 1–5, with 20 sequences for each m.

| File | Description |
|---|---|
| `rb_sequences.json` | All 100 IRB sequences |
| `rb_sequences.csv` | All 100 IRB sequences in tabular CSV format (`m`, `seq_id`, pipe-separated gate strings, recovery gate) |
| `cliffords.csv` | The 24 single-qubit Cliffords (`C00`–`C23`): gates in time order, images of Pauli X and Z, and logical class |
| `generate_sequences.py` | Sequence-generation script with fixed seed `20261019`; re-running reproduces the identical files |

Protocol: |0000⟩_L → 1 QEC cycle → m × [transversal gate g_k + 1 QEC cycle] → recovery gate → Z-basis readout.

- Transversal gates: the same single-qubit Clifford applied to all 18 data qubits, sampled uniformly from the 24 Cliffords at each step.
- Gate strings are written in time order (e.g., `ZSH` means apply Z, then S, then H); gates within a sequence in the CSV file are separated by `|`.
- The logical class (`I`, `H`, `S`, `H,S`, `S,H`, `H,S,H`) determines the logical action.
- The recovery gate is the exact inverse of g_m⋯g_1, so the ideal readout returns `0` on all four logical qubits.
