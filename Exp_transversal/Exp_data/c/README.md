# c — Z- and X-references (`memory_Z`, `memory_X`)

|0⟩^18 → R QEC cycles → Z readout (preparing |0000⟩_L in cycle 1), or |+⟩^18 → R QEC cycles → X readout (preparing |++++⟩_L in cycle 1): the Z- and X-references of the IRB analysis (`Z → a_J`, `X → b_J`; denoted `a_S`, `b_S` in `../../analyze_rb.py`). Files `{R}cycle_merged_{Z|X}.mat` (datasets `memory_{Z|X}_N{R}`); variables follow `../../../Exp_memory/Exp_data/README.md` (`initial_state` is all-zero `uint8`), and `python ../data_preprocess.py` (`../../decode_experiment.py` runs it automatically) writes `../syndrome/memory_{Z|X}_N{R}_syndrome.mat`.

| R | Z shots | X shots |
|---|---|---|
| 2 | 51,234 | 47,039 |
| 3 | 21,409 | 19,278 |
| 4 | 8,489 | 7,940 |
| 5 | 7,374 | 7,202 |
| 6 | 6,123 | 5,143 |
