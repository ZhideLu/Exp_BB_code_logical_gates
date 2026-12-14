# Raw data of the memory experiment

Z- and X-basis memory, N = 1..6 QEC cycles: `{N}cycle_merged_{X|Z}.mat` (12 files). Each shot starts from a
random product state (|0⟩/|1⟩ for Z, |+⟩/|−⟩ for X). X6 is not measured, check qubits are not reset,
and shots with a |2⟩ readout were removed.

| N | Z shots | X shots |
|---|---|---|
| 1 | 118,006 | 116,375 |
| 2 | 44,121 | 44,737 |
| 3 | 56,006 | 57,988 |
| 4 | 46,604 | 44,751 |
| 5 | 43,143 | 42,969 |
| 6 | 40,265 | 40,867 |

## Variables (uint8, one row per shot)

| Variable | Size | Content |
|---|---|---|
| `initial_state` | n × 18 | prepared data-qubit bits |
| `check_readouts` | n × 17N | raw check readouts of QEC cycles 1..N; cycle j is `[:, 17(j−1) : 17j]` |
| `final_state` | n × 18 | data readout (Z: &#124;1⟩ → 1; X: &#124;−⟩ → 1) |

Data qubits: columns 0–8 = L0–L8, 9–17 = R0–R8. Checks of a QEC cycle:

| Column | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Check | X0 | X1 | X2 | X3 | X4 | X5 | X7 | X8 | Z0 | Z1 | Z2 | Z3 | Z4 | Z5 | Z6 | Z7 | Z8 |

## Preprocessing

```bash
python data_preprocess.py          # all 12 files -> syndrome/{N}cycle_{X|Z}_syndrome.mat
```

With m_j the raw readout of QEC cycle j: stabilizer values y_j = m_j ⊕ m_{j−1}, y_0 = H·initial_state,
y_{N+1} = H·final_state (checks of the run's basis only); syndromes z_j = y_j ⊕ y_{j−1}.

| Variable | Content |
|---|---|
| `detectors` | n × D, all defined syndrome bits (decoder input): z_1 (run's basis), z_2 … z_N (all 17 checks), z_{N+1} (run's basis) |
| `logical_flip` | n × 4, logical readout ⊕ logical initial value (what the decoder predicts) |
| `stabilizer`, `syndrome` | n × (N+2) × 17 and n × (N+1) × 17; undefined entries are 0 |
| `stabilizer_mask`, `syndrome_mask` | 1 = defined entry; mask before averaging over shots |

## Check supports and logical operators

Xi and Zi have the same support (HX = [A | B], HZ = [Bᵀ | Aᵀ], A = x + 1 + y², B = y + 1 + x²).

| Check | Support |
|---|---|
| X0 / Z0 | L0 L2 L3 R0 R1 R6 |
| X1 / Z1 | L0 L1 L4 R1 R2 R7 |
| X2 / Z2 | L1 L2 L5 R0 R2 R8 |
| X3 / Z3 | L3 L5 L6 R0 R3 R4 |
| X4 / Z4 | L3 L4 L7 R1 R4 R5 |
| X5 / Z5 | L4 L5 L8 R2 R3 R5 |
| X6 / Z6 | L0 L6 L8 R3 R6 R7 (X6 not measured) |
| X7 / Z7 | L1 L6 L7 R4 R7 R8 |
| X8 / Z8 | L2 L7 L8 R5 R6 R8 |

| k (Lq_{k+1}) | LX_k (= X̄_{k+1}) | LZ_k (= Z̄_{k+1}) |
|---|---|---|
| 0 | L0 L2 L4 L5 L6 L7 | L0 L2 L3 L4 L8 R0 |
| 1 | L1 L2 L3 L4 L6 L8 | L0 L1 L4 L5 L6 R1 |
| 2 | L0 R0 R1 R4 R6 R8 | R0 R1 R3 R5 R7 R8 |
| 3 | L2 R0 R2 R3 R7 R8 | R1 R2 R3 R4 R6 R8 |
