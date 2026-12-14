# a — transversal-gate IRB

|0000⟩_L (`|0⟩^18` before cycle 1) → 1 QEC cycle → m × [transversal Clifford + 1 QEC cycle] → recovery gate → Z readout. The gates of sequence s are in `../../rand_sequence/rb_sequences.json`.

Files `{R}cycle_m{m}_seq{s}.mat` (R = m + 1 QEC cycles, s = 0..19; datasets `RB_m{m}_seq{s:02d}`). Each file stores `initial_state` (`n × 18` `uint8`, all `0`), `check_readouts` (`n × 17R` `uint8`), `final_state` (`n × 18` `uint8`) as in `../../../Exp_memory/Exp_data/README.md`, plus `seq_id` (`n × 1` `int32`, equal to `s`). `python ../data_preprocess.py` (`../../decode_experiment.py` runs it automatically) writes `../syndrome/RB_m{m}_seq{s:02d}_syndrome.mat`.

| m | Shots | Per sequence |
|---|---|---|
| 1 | 1,012,619 | 48,586–52,509 |
| 2 | 406,114 | 19,184–22,464 |
| 3 | 167,994 | 7,784–8,933 |
| 4 | 129,020 | 6,059–7,108 |
| 5 | 107,268 | 5,063–6,151 |
