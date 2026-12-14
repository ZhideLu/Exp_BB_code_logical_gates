"""Stim model of the experimental [[18,4,4]] BB-code memory circuit, with check
qubit X6 removed, and the detector error model (DEM) built from it.

The same circuit as ../LG_BB_codes.memory_circuit (identical detector error
model, checked by ../check_circuits.py), kept here so that Exp_memory is
self-contained. Check X6 does not exist: its Hadamards, CZs, single-qubit noise,
readout and detectors are all dropped. In every CZ layer that contains X-check
CZs (layers 2-7), the data qubit that would have coupled to X6 therefore idles
and receives idle noise.

Noise model (same placement as LG_BB_codes.py; defaults: ../Experiment_params/experiment setup.md):
  p_sq                DEPOLARIZE1 after every single-qubit-gate layer
  p_cz                DEPOLARIZE2 after every CZ
  p_idle              DEPOLARIZE1 on qubits idling during a CZ layer
  p_check_misclassify X_ERROR that flips only the recorded outcome of a check
                      measurement; the qubit state is restored afterwards with an
                      ancilla (CX trick), so nothing is carried into the next round.
  p_check_readout     X_ERROR on a check qubit before its measurement. It flips the
                      recorded outcome AND the qubit state; since check qubits are
                      not reset, the flip is carried into the next round.
  p_data_misclassify  flips only the recorded outcome of the final data
                      measurement (M(p))
  p_data_readout      X_ERROR on a data qubit before the final measurement
  p_DD                DEPOLARIZE1 on all data qubits between rounds (during the
                      check-qubit readout / dynamical decoupling)
  p_crosstalk         not modeled (a nonzero value is ignored, with a warning)
The readout errors of ../Experiment_params/experiment setup.md are split evenly between
misclassification and readout (p_check_misclassify = p_check_readout =
error_rate_check_meas / 2, p_data_misclassify = p_data_readout =
error_rate_data_meas / 2).

Detector ordering (identical to the `detectors` array of the preprocessed
experimental data, Exp_data/syndrome/{N}cycle_{X|Z}_syndrome.mat):
  round 1          : same-basis checks
  rounds 2..N      : all 17 checks (X0..X5, X7, X8, Z0..Z8)
  final data layer : same-basis checks
"XZ" decoding keeps only the same-basis detectors; "XYZ" keeps all of them.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass

import numpy as np
import stim

# Code: l = m = 3, A = x + y^0 + y^2, B = y + x^0 + x^2, HX = [A|B], HZ = [B^T|A^T]
ELL, M = 3, 3
A_POLY = (1, 0, 2)   # A = x^a1 + y^a2 + y^a3
B_POLY = (1, 0, 2)   # B = y^b1 + x^b2 + x^b3
N2 = ELL * M         # 9 checks of each type, 9 L and 9 R data qubits
N_DATA = 2 * N2      # 18
REMOVED_X = (6,)     # X6 is not part of the experiment
NUM_LOGICAL = 4

# CZ schedule (layer t = 1..7; index 0 unused), same as LG_BB_codes.SX / SZ (SI Tab. S1)
SX = ["idle", "idle", 1, 4, 3, 5, 0, 2]
SZ = ["idle", 3, 5, 0, 1, 2, 4, "idle"]

# Logical operators (data-qubit indices, 0..8 = L0..L8, 9..17 = R0..R8),
# same as INDEX_LX / INDEX_LZ in LG_BB_codes.py and in data_preprocess.py
INDEX_LX = [[0, 2, 4, 5, 6, 7], [1, 2, 3, 4, 6, 8], [0, 9, 10, 13, 15, 17], [2, 9, 11, 12, 16, 17]]
INDEX_LZ = [[0, 2, 3, 4, 8, 9], [0, 1, 4, 5, 6, 10], [9, 10, 12, 14, 16, 17], [10, 11, 12, 13, 15, 17]]

# Qubit indices in the Stim circuit (same as LG_BB_codes.py)
X_INDEX = [i for i in range(N2) if i not in REMOVED_X]       # X checks: qubits 0..8 minus 6
Z_INDEX = list(range(N2))
XCHECK = list(X_INDEX)                                       # [0,1,2,3,4,5,7,8]
DATA_L = list(range(N2, 2 * N2))                             # 9..17
DATA_R = list(range(2 * N2, 3 * N2))                         # 18..26
ZCHECK = [3 * N2 + i for i in Z_INDEX]                       # 27..35
NUM_CHECK_X = len(XCHECK)                                    # 8
NUM_CHECK_Z = len(ZCHECK)                                    # 9
NUM_CHECKS = NUM_CHECK_X + NUM_CHECK_Z                       # 17
CHECK_NAMES = [f"X{i}" for i in X_INDEX] + [f"Z{i}" for i in Z_INDEX]
ANCILLA_OFFSET = 100   # ancillas used to model p_check_misclassify (one per check per round)


@dataclass(frozen=True)
class NoiseParams:
    """Circuit-level Pauli noise parameters (defaults: ../Experiment_params/experiment setup.md, computed from
    ../Experiment_params/gate_readout_error.xlsx; the same as LG_BB_codes.NoiseParams)."""
    p_sq: float = 0.00092                # error_rate_H
    p_cz: float = 0.0105                 # error_rate_cz
    p_crosstalk: float = 0.0
    p_idle: float = 0.0029               # error_rate_idle
    p_check_misclassify: float = 0.01265  # error_rate_check_meas / 2
    p_check_readout: float = 0.01265      # error_rate_check_meas / 2
    p_data_misclassify: float = 0.0152    # error_rate_data_meas / 2
    p_data_readout: float = 0.0152        # error_rate_data_meas / 2
    p_DD: float = 0.0257                 # error_DD = 2.57 %

    def to_dict(self):
        return asdict(self)


def _shift(n, k):
    return np.roll(np.eye(n, dtype=int), k, axis=1)


def _code_matrices():
    x = {i: np.kron(_shift(ELL, i), np.eye(M, dtype=int)) for i in range(ELL)}
    y = {i: np.kron(np.eye(ELL, dtype=int), _shift(M, i)) for i in range(M)}
    A1, A2, A3 = x[A_POLY[0] % ELL], y[A_POLY[1] % M], y[A_POLY[2] % M]
    B1, B2, B3 = y[B_POLY[0] % M], x[B_POLY[1] % ELL], x[B_POLY[2] % ELL]
    return A1, A2, A3, B1, B2, B3


A1, A2, A3, B1, B2, B3 = _code_matrices()


def _neighbors():
    """Data neighbor of each check in each of the 6 CZ directions (as in LG_BB_codes)."""
    nbs = {}
    for i in X_INDEX:
        for d, mat in enumerate((A1, A2, A3)):
            nbs[(("X", i), d)] = N2 + int(np.flatnonzero(mat[i, :])[0])          # L data qubit
        for d, mat in enumerate((B1, B2, B3)):
            nbs[(("X", i), 3 + d)] = 2 * N2 + int(np.flatnonzero(mat[i, :])[0])  # R data qubit
    for i in Z_INDEX:
        for d, mat in enumerate((B1, B2, B3)):
            nbs[(("Z", i), d)] = N2 + int(np.flatnonzero(mat[:, i])[0])
        for d, mat in enumerate((A1, A2, A3)):
            nbs[(("Z", i), 3 + d)] = 2 * N2 + int(np.flatnonzero(mat[:, i])[0])
    return nbs


NBS = _neighbors()


def check_qubit(kind, i):
    return i if kind == "X" else 3 * N2 + i


def check_support(kind, i):
    """Data-qubit Stim indices coupled to check (kind, i)."""
    return [NBS[((kind, i), d)] for d in range(6)]


# Circuit
def _ancilla(cycle, q):
    return ANCILLA_OFFSET + 2 * N_DATA * cycle + q


def _cycle_circuit(cycle, basis, noise):
    c = stim.Circuit()
    c.append("H", XCHECK + DATA_L + ZCHECK)
    c.append("DEPOLARIZE1", XCHECK + DATA_L + ZCHECK, noise.p_sq)

    all_data = DATA_L + DATA_R
    all_checks = XCHECK + ZCHECK
    for t in range(1, 8):
        c.append("TICK")
        cz, busy = [], set()
        if SZ[t] != "idle":
            for i in Z_INDEX:
                d = NBS[(("Z", i), SZ[t])]
                cz += [d, check_qubit("Z", i)]
                busy.update((d, check_qubit("Z", i)))
        if SX[t] != "idle":
            for i in X_INDEX:                       # X6 skipped: its data neighbor idles
                d = NBS[(("X", i), SX[t])]
                cz += [check_qubit("X", i), d]
                busy.update((d, check_qubit("X", i)))
        c.append("CZ", cz)
        c.append("DEPOLARIZE2", cz, noise.p_cz)
        idle = [q for q in all_data + ZCHECK + XCHECK if q not in busy]
        if idle:
            c.append("I", idle)
            c.append("DEPOLARIZE1", idle, noise.p_idle)
        if t in (2, 5):
            c.append("H", all_data)
            c.append("DEPOLARIZE1", XCHECK + all_data + ZCHECK, noise.p_sq)

    c.append("H", XCHECK + DATA_L + ZCHECK)
    c.append("DEPOLARIZE1", XCHECK + all_data + ZCHECK, noise.p_sq)

    # Check readout: p_check_readout flips the state (persists, no reset);
    # p_check_misclassify flips only the record (state restored through the ancilla).
    c.append("X_ERROR", all_checks, noise.p_check_readout)
    for q in all_checks:
        c.append("CX", [q, _ancilla(cycle, q)])
    c.append("X_ERROR", all_checks, noise.p_check_misclassify)
    c.append("M", all_checks)
    for q in all_checks:
        c.append("CX", [q, _ancilla(cycle, q)])
    for q in all_checks:
        c.append("CX", [_ancilla(cycle, q), q])

    # Detectors (check qubits are not reset):
    #   round 1: z_1 = m_1 (same-basis checks only; the initial state is |0..0> or |+..+>)
    #   round 2: z_2 = m_2
    #   round j >= 3: z_j = m_j xor m_{j-2}
    if cycle == 0:
        offs = range(-NUM_CHECK_Z, 0) if basis == "Z" else range(-NUM_CHECKS, -NUM_CHECK_Z)
        for off in offs:
            c.append("DETECTOR", [stim.target_rec(off)], [cycle, off])
    elif cycle == 1:
        for off in range(-NUM_CHECKS, 0):
            c.append("DETECTOR", [stim.target_rec(off)], [cycle, off])
    else:
        for off in range(-NUM_CHECKS, 0):
            c.append("DETECTOR", [stim.target_rec(off), stim.target_rec(off - 2 * NUM_CHECKS)], [cycle, off])
    return c


def _final_measurement(num_cycles, basis, noise):
    c = stim.Circuit()
    all_data = DATA_L + DATA_R
    if basis == "X":
        c.append("H", all_data)
    # p_data_readout flips state and record, p_data_misclassify only the record
    c.append("X_ERROR", all_data, noise.p_data_readout)
    if noise.p_data_misclassify:
        c.append("M", all_data, noise.p_data_misclassify)
    else:
        c.append("M", all_data)

    # z_{N+1} = (H . final data) xor m_N xor m_{N-1}
    if basis == "Z":
        offs, kind, idx = range(-NUM_CHECK_Z, 0), "Z", Z_INDEX
    else:
        offs, kind, idx = range(-NUM_CHECKS, -NUM_CHECK_Z), "X", X_INDEX
    for off, i in zip(offs, idx):
        targets = [stim.target_rec(q - N2 - N_DATA) for q in check_support(kind, i)]
        targets.append(stim.target_rec(-N_DATA + off))
        if num_cycles > 1:
            targets.append(stim.target_rec(-N_DATA - NUM_CHECKS + off))
        c.append("DETECTOR", targets, (num_cycles, off))

    index_l = INDEX_LZ if basis == "Z" else INDEX_LX
    for k in range(NUM_LOGICAL):
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(j - N_DATA) for j in index_l[k]], k)
    return c


def _keep_same_basis_detectors(circuit, basis):
    """XZ decoding: drop the detectors of opposite-basis checks."""
    out = stim.Circuit()
    for inst in circuit:
        if isinstance(inst, stim.CircuitInstruction) and inst.name == "DETECTOR":
            off = inst.gate_args_copy()[1]
            is_x_check = off < -NUM_CHECK_Z
            if (basis == "Z" and is_x_check) or (basis == "X" and not is_x_check):
                continue
        out.append(inst)
    return out


def build_memory_circuit(num_cycles, basis="Z", noise=NoiseParams(), decoding="XYZ"):
    """Noisy memory circuit with N = num_cycles rounds of stabilizer measurement."""
    basis, decoding = basis.upper(), decoding.upper()
    assert basis in ("X", "Z") and decoding in ("XYZ", "XZ") and num_cycles >= 1
    if noise.p_crosstalk:
        warnings.warn("p_crosstalk is not modeled in this circuit and is ignored")

    c = stim.Circuit()
    c.append("R", XCHECK + DATA_L + DATA_R + ZCHECK)
    c.append("R", [_ancilla(cyc, q) for cyc in range(num_cycles) for q in XCHECK + ZCHECK])
    if basis == "X":
        c.append("H", DATA_L + DATA_R)
    for cyc in range(num_cycles):
        c += _cycle_circuit(cyc, basis, noise)
        if cyc < num_cycles - 1:
            c.append("DEPOLARIZE1", DATA_L + DATA_R, noise.p_DD)
    c += _final_measurement(num_cycles, basis, noise)
    if decoding == "XZ":
        c = _keep_same_basis_detectors(c, basis)
    return c


# Detector layout and selection
def detector_layout(num_cycles, basis="Z", decoding="XYZ"):
    """List of (layer, check_name) for every detector, in circuit order.
    layer = 1..N for check rounds and N+1 for the final data readout."""
    basis, decoding = basis.upper(), decoding.upper()
    layout = []
    for layer in range(1, num_cycles + 2):
        boundary = layer in (1, num_cycles + 1)
        for name in CHECK_NAMES:
            same = name[0] == basis
            if (boundary or decoding == "XZ") and not same:
                continue
            layout.append((layer, name))
    return layout


def select_detectors(detectors_xyz, num_cycles, basis="Z", decoding="XYZ"):
    """Map the full (XYZ-ordered) `detectors` array of the preprocessed data to
    the detector set of the requested decoding mode."""
    detectors_xyz = np.asarray(detectors_xyz)
    full = detector_layout(num_cycles, basis, "XYZ")
    assert detectors_xyz.shape[1] == len(full), "detector count does not match num_cycles"
    if decoding.upper() == "XYZ":
        return detectors_xyz
    keep = [k for k, (_, name) in enumerate(full) if name[0] == basis.upper()]
    return detectors_xyz[:, keep]


# Detector error model
@dataclass
class DemMatrices:
    circuit: stim.Circuit
    dem: stim.DetectorErrorModel
    check_matrix: object        # scipy.sparse, detectors x error mechanisms
    observables_matrix: object  # scipy.sparse, observables x error mechanisms
    error_priors: np.ndarray    # prior probability of each error mechanism


def build_dem(num_cycles, basis="Z", noise=NoiseParams(), decoding="XYZ"):
    """Circuit -> detector error model -> check matrices (relay_bp.stim.CheckMatrices)."""
    from relay_bp.stim import CheckMatrices

    circuit = build_memory_circuit(num_cycles, basis, noise, decoding)
    dem = circuit.detector_error_model()
    cm = CheckMatrices.from_dem(dem)
    return DemMatrices(circuit, dem, cm.check_matrix, cm.observables_matrix,
                       np.asarray(cm.error_priors, dtype=np.float64))
