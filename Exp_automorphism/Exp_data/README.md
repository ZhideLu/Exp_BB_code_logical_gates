# Raw data of the Auto(x) and Auto(x²) benchmark

| Files | Gate | Input | Readout | Datasets |
|---|---|---|---|---|
| `autox_b{b}_prep{Z\|X}.mat` | Auto(x) | logical Z- or X-basis state **s** (`b` in filename) | input basis | `auto_x_{Z\|X}` |
| `autox2_b{b}_prep{Z\|X}.mat` | Auto(x²) | logical Z- or X-basis state **s** (`b` in filename) | input basis | `auto_x2_{Z\|X}` |

Input → 1 QEC cycle → readout of the check qubits → gate → immediate readout of all data qubits. One
file per logical input s = s1 s2 s3 s4 (`b = b1 b2 b3 b4` in filenames, 16 per basis); the 16 files of a gate and basis form one
dataset. The inputs are those of `../../Exp_reference/Exp_data/README.md`; the initial_state of
every file is checked against the input of its name. Shots with a |2⟩ readout were removed by the
experimentalists.

| Dataset | Shots | Per input |
|---|---|---|
| `auto_x_Z` | 505,835 | 30,205–33,560 |
| `auto_x_X` | 482,706 | 29,193–31,673 |
| `auto_x2_Z` | 502,221 | 29,911–33,595 |
| `auto_x2_X` | 500,407 | 30,740–31,987 |

## Variables (one row per shot)

| Variable | Size | Content |
|---|---|---|
| `initial_state` | n × 18 | prepared data-qubit bits (Z: &#124;1⟩ → 1; X: &#124;−⟩ → 1), the same in every row of a file |
| `check_readouts` | n × 17 | raw check readouts of the QEC cycle |
| `final_state` | n × 18 | data readout in the input basis (Z: &#124;1⟩ → 1; X: &#124;−⟩ → 1), after the gate |

Data qubits: L0–L8, R0–R8 (the positions after the gate). Checks: X0 X1 X2 X3 X4 X5 X7 X8 Z0 … Z8
(X6 is not measured).

## Preprocessing

`python data_preprocess.py` (`../decode_experiment.py` does it automatically) writes
`syndrome/{name}_syndrome.mat`: `detectors` (decoder input), `logical_flip` (n × 4, 1 = output
differs from the ideal output before decoding), `input_bits` (n × 4), `input_in_code_space`,
`detector_layer` (1 = QEC cycle, 2 = final readout) and `detector_check`.
