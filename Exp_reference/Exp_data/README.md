# Raw data of the reference

| Files | Input | Readout | Datasets |
|---|---|---|---|
| `ref_b{b}_prepZ.mat` | logical Z-basis state **s** (`b` in filename) | Z | `ref_Z` |
| `ref_b{b}_prepX.mat` | logical X-basis state **s** (`b` in filename) | X | `ref_X` |

Input → 1 QEC cycle → readout of the check qubits → readout of all data qubits (after the checks, as
before the gate in Exp_automorphism and Exp_fold). One file per logical input s = s1 s2 s3 s4 (`b = b1 b2 b3 b4` in filenames, 16
per basis); the 16 files of a basis form one dataset. The initial_state of every file is checked
against the input of its name. Shots with a |2⟩ readout were removed by the experimentalists.

| Dataset | Shots | Per input |
|---|---|---|
| `ref_Z` | 525,591 | 31,857–34,012 |
| `ref_X` | 508,735 | 31,039–32,960 |

## Inputs

The product state of the logical basis state **s** (`b`): |0⟩^18 (Z basis) or |+⟩^18 (X basis), then every
data qubit in an odd number of the supports with s_i = 1 (`b_i = 1`) flipped to |1⟩ (|−⟩). Every check of the
input basis is +1 on these states. The same inputs are used in Exp_automorphism and Exp_fold;
`python ../../gate_benchmark.py` prints all 32.

| i | Z-basis input: support of X̄_i | X-basis input: support of Z̄_i |
|---|---|---|
| 1 | L0 L2 L4 L5 L6 L7 | L0 L2 L3 L4 L8 R0 |
| 2 | L1 L2 L3 L4 L6 L8 | L0 L1 L4 L5 L6 R1 |
| 3 | L0 R0 R1 R4 R6 R8 | R0 R1 R3 R5 R7 R8 |
| 4 | L2 R0 R2 R3 R7 R8 | R1 R2 R3 R4 R6 R8 |

## Variables (one row per shot)

| Variable | Size | Content |
|---|---|---|
| `initial_state` | n × 18 | prepared data-qubit bits (Z: &#124;1⟩ → 1; X: &#124;−⟩ → 1), the same in every row of a file |
| `check_readouts` | n × 17 | raw check readouts of the QEC cycle |
| `final_state` | n × 18 | data readout in the input basis (Z: &#124;1⟩ → 1; X: &#124;−⟩ → 1) |

Data qubits: L0–L8, R0–R8. Checks: X0 X1 X2 X3 X4 X5 X7 X8 Z0 … Z8 (X6 is not measured).

## Preprocessing

`python data_preprocess.py` (`../decode_experiment.py` does it automatically) writes
`syndrome/{name}_syndrome.mat`: `detectors` (decoder input), `logical_flip` (n × 4, 1 = output
differs from the input before decoding), `input_bits` (n × 4), `input_in_code_space`,
`detector_layer` (1 = QEC cycle, 2 = final readout) and `detector_check`.
