# Exp_logical_gates_BB_codes

1. The X6–L8 coupler on the chip is not functional, so the stabilizer of check X6 cannot be measured. In the memory experiment, the X6 syndrome is therefore not used in the decoding. In the decoding of transversal-gate interleaved randomized benchmarking (IRB) and its Z-, X-, and M-reference experiments, the transversal gates exchange X- and Z-type checks, so both checks, X6 and Z6, are left out of the decoding.
2. The chip has no reset, so the accumulation of the check readouts has to be taken into account.
3. The SWAP gates of the automorphism and fold-H gates are decomposed into three CZ gates interleaved with Hadamard gates. We only need Auto(x), Auto(x^2), and fold-H.



# Average calibration of component error rates

Computed from Experiment_params/gate_readout_error.xlsx; 

DD_time = 800 ns                # readout_time: read_len_ns of all 18 check qubits
cycle_time = 30 * 4 + 80 * 7 + 800 = 1480 ns

T1 = 51.53 us                   # T1: mean of 36 qubits

T_{phi,CPMG} = 62.41 us         # sheet 'Tphi CPMG' ('Tphi (us)'): mean of 36 qubits

error_rate_idle = 0.0029        # sheet 'idle' (p_i / NoiseParams.p_idle): mean of the 36 per-qubit means (over each qubit's idle CZ layers) = 0.00293

error_rate_H = 0.00092          # sheet 'sq_gate' (p_s / NoiseParams.p_sq, parallel single-qubit gates): mean of 36 qubits = 0.000924

error_rate_cz = 0.0105          # sheet 'CZ' (p_cz / NoiseParams.p_cz): mean of 102 couplers (7 parallel layers) = 0.01046; sheet 'CZ_isolated' = 0.0067 (102 couplers, 0.00675); crosstalk diff = 0.0038 (exact diff 0.00372)

error_rate_check_meas = 0.0253  # readout_3state: mean of 17 measured check qubits (no X6) of (1 - (MF0+MF1)/2)/2 = 0.02526 (half of the errors read as |2>, discarded)

error_rate_data_meas = 0.0304   # readout_3state: mean of 18 data qubits of (1 - (MF0+MF1)/2)/2 = 0.03039 (half of the errors read as |2>, discarded)

error_DD = 2.57%                # DD: mean of 18 data qubits = 2.573%
