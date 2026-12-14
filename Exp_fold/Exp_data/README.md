# Raw data of the fold-H benchmark

| Files | Input | Readout | Datasets |
|---|---|---|---|
| `foldh_b{b}_prepZ_roX.mat` | logical Z-basis state **s** (`b` in filename) | X | `fold_H_Z` |
| `foldh_b{b}_prepX_roZ.mat` | logical X-basis state **s** (`b` in filename) | Z | `fold_H_X` |

Input → 1 QEC cycle → readout of the check qubits → fold-H → immediate readout of all data qubits
in the complementary basis (`_ro`). One file per logical input s = s1 s2 s3 s4 (`b` in the filename, 16 per basis); the 16 files
of a basis form one dataset. The inputs are those of `../../Exp_reference/Exp_data/README.md`; the
initial_state of every file is checked against the input of its name. Shots with a |2⟩ readout were
removed by the experimentalists.

| Dataset | Shots | Per input |
|---|---|---|
| `fold_H_Z` | 513,425 | 30,680–33,441 |
| `fold_H_X` | 504,082 | 31,210–31,960 |

## Variables (one row per shot)

| Variable | Size | Content |
|---|---|---|
| `initial_state` | n × 18 | prepared data-qubit bits in the input basis (Z: &#124;1⟩ → 1; X: &#124;−⟩ → 1), the same in every row of a file |
| `check_readouts` | n × 17 | raw check readouts of the QEC cycle |
| `final_state` | n × 18 | data readout in the readout basis `_ro` (Z: &#124;1⟩ → 1; X: &#124;−⟩ → 1), after the gate |

Data qubits: L0–L8, R0–R8 (the positions after the gate). Checks: X0 X1 X2 X3 X4 X5 X7 X8 Z0 … Z8
(X6 is not measured).

## Preprocessing

`python data_preprocess.py` (`../decode_experiment.py` does it automatically) writes
`syndrome/{name}_syndrome.mat`: `detectors` (decoder input), `logical_flip` (n × 4, 1 = output
differs from the ideal output before decoding), `input_bits` (n × 4), `input_in_code_space`,
`detector_layer` (1 = QEC cycle, 2 = final readout) and `detector_check`.
