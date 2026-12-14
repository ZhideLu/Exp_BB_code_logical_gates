# b — M-reference (`M_memory`)

|0000⟩_L (`|0⟩^18` before cycle 1) → 1 QEC cycle → Trans(HSH) → N QEC cycles → Trans(HSH)⁻¹ → Z readout, with HSH = √X on every data qubit (datasets `M_memory_N{N}`, R = N + 1 total QEC cycles).
Variables follow `../../../Exp_memory/Exp_data/README.md` (`initial_state` is all-zero `uint8`); `python ../data_preprocess.py` (`../../decode_experiment.py` runs it automatically) writes `../syndrome/M_memory_N{N}_syndrome.mat`.

| N | File | Shots |
|---|---|---|
| 1 | `2cycle_merged_Z.mat` | 50,435 |
| 2 | `3cycle_merged_Z.mat` | 20,442 |
| 3 | `4cycle_merged_Z.mat` | 8,610 |
| 4 | `5cycle_merged_Z.mat` | 6,759 |
| 5 | `6cycle_merged_Z.mat` | 5,050 |
