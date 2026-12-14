# Raw data of the logical GHZ and Bell states

| Files | State | Prepared logical state (after cycle 1) | Gate | Readout | Datasets |
|---|---|---|---|---|---|
| `GHZ_{X\|Z}.mat` | GHZ | &#124;+000⟩_L | Trans(H) | X / Z | `GHZ_{X\|Z}` |
| `Bell_H_{X\|Z}.mat` | Bell | &#124;000+⟩_L | Trans(H) | X / Z | `Bell_H_{X\|Z}` |

Physical initialization (single-qubit product states + two physical Bell pairs) → 1 QEC cycle (preparing |+000⟩_L or |000+⟩_L) → Trans(H) → immediate readout of all data qubits in the X or Z basis.

| Dataset | Shots |
|---|---|
| `GHZ_X` | 47,315 |
| `GHZ_Z` | 47,054 |
| `Bell_H_X` | 44,962 |
| `Bell_H_Z` | 45,058 |

## Logical stabilizers

Parity of `final_state` on the listed data qubits; ideal value +1 (for `Bell_H` `X̄1X̄2`, the 12-qubit support corresponds to `Z̄1·S'·Z̄2·Z̄3` prior to `Trans(H)`, incorporating the Z-type check `S' = Z0` so its ideal parity is deterministically +1).

| State | Readout | Stabilizer | Data qubits |
|---|---|---|---|
| GHZ | X | X̄2X̄3 | R1 R2 R3 R4 R6 R8 |
| GHZ | X | X̄3X̄4 | L0 L1 L4 L5 L6 R1 |
| GHZ | Z | Z̄2Z̄3Z̄4 | L0 L2 L4 L5 L6 L7 |
| Bell_H | X | X̄1X̄2 | L0 L1 L5 L6 L8 R0 R1 R3 R5 R6 R7 R8 |
| Bell_H | Z | Z̄1Z̄2 | L2 R0 R2 R3 R7 R8 |

## Variables (one row per shot)

| Variable | Size | Content |
|---|---|---|
| `initial_state` | n × 18 | all-zero `uint8` placeholder (unused; GHZ and Bell circuits start from fixed physical states) |
| `check_readouts` | n × 17 | raw check readouts of the QEC cycle (`X0..X5, X7, X8, Z0..Z8`; `X6` is not measured) |
| `final_state` | n × 18 | data-qubit readout (`L0..L8, R0..R8`) in the readout basis (`Z`: &#124;1⟩ → 1; `X`: &#124;−⟩ → 1) |

## Preprocessing

`python data_preprocess.py` (`../decode_experiment.py` does it automatically) writes `syndrome/{name}_syndrome.mat`: `detectors` (decoder input), `logical_flip` (1 = measured stabilizer parity is −1 before decoding), `logical_readout`, `observable_names`, `observable_supports`, `detector_layer` (1 = QEC cycle, 2 = final readout), and `detector_check`.
