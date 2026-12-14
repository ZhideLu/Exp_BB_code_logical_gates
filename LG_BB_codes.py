"""Circuit-level model of the experiments on the [[18,4,4]] bivariate bicycle (BB)
code on a 36-qubit superconducting quantum processor. It is shared by the decoding of the experimental data
(Exp_memory, Exp_transversal, Exp_reference, Exp_automorphism, Exp_fold, Exp_GHZ_Bell) and by
its Pauli simulation (decode_experiment.py --simulate); the simulation of the memory
experiment (Exp_memory/Pauli_simulation) uses Exp_memory/exp_circuit.py (the same DEM).
Notation and conventions follow the Supplementary Information (SI).

Experimental configuration (Experiment_params/experiment setup.md)
------------------------------------------------------------------
1. The X6-L8 coupler is broken. In the syndrome extraction circuit the six CZ
   gates of check X6, its Hadamards and its readout are not performed; the data
   qubit that would couple to X6 idles in that CZ layer. Check Z6 is measured
   normally. Memory and gate experiments decode without X6; the transversal-
   gate RB and M-memory experiments also leave Z6 out of the decoding, because
   the transversal gates exchange the roles of X6 and Z6.
   The X6 qubit itself still works: the Auto(x) and Auto(x^2) walks use it as a
   SWAP station through the R3-X6 and X6-R6 couplers.
2. No reset. Check qubits are not reset between rounds, so the raw readout of a
   check accumulates: m_j = m_{j-1} xor s_j, where s_j is the stabilizer value.
3. SWAP = three CZ gates interleaved with Hadamard gates. The automorphism gates
   are Auto(x) and Auto(x^2) (B-type length-2 walks, Methods: Shift automorphisms). The fold-
   transversal Hadamard gate Fold(H) = Trans(H) P_tau is one length-2 walk
   through the check qubits of checks 0, 1, 3, 5, 7, 8 followed by H on all
   data qubits (Methods: Fold-H logical gate).

Detectors
---------
Detectors and observables are generated automatically by `CircuitBuilder`. It
keeps the list of data-qubit Pauli operators whose values are known from
earlier measurement records ("known parities": the stabilizers measured in the
last round, and the parities fixed by the state preparation), transports them
through every gate (transversal Clifford, data permutation), and writes
  detector  = (new value of a check) xor (product of known parities that equals
              the same Pauli operator; the smallest such product is used)
  observable = (final data parity on a logical representative) xor (product of
              initial parities that equals it)
Check X6 is replaced automatically by a product of other X checks
(X6 = X0 X2 X4 X5 X7 = X1 X2 X3 X4 X8). For the entangled initial states (GHZ/Bell,
product_detectors=True) products of checks that are fixed only jointly (e.g. Z1 Z3 for
|+000>_L) give detectors as well. The "value" of a check in a round is
y_j = m_j xor (content of its check qubit before the round), which accounts for
the missing reset; a walk moves the check-qubit contents, and this is tracked.
`stim.Circuit.detector_error_model()` then verifies that every detector and
observable is deterministic.

Raw experimental data are converted into detection events with the circuit's
own measurements-to-detections converter (`raw_to_detectors`), so the data and
the detector error model (DEM) always use the same detector definitions. The
measurement record of every circuit is
  [virtual readout of the prepared product state (18, product-state inputs only)]
  [round 1: 17 checks X0..X5, X7, X8, Z0..Z8] ... [round R]
  [final readout of the 18 data qubits L0..L8, R0..R8]
which is exactly the column order of the raw data (initial_state,
check_readouts, final_state).

For the memory experiment, `memory_circuit` gives the same DEM and the same
detectors (same order) as Exp_memory/exp_circuit.py and
Exp_memory/Exp_data/data_preprocess.py (checked in check_circuits.py).

Inputs of the gate benchmark (SI Sec. 2.2)
------------------------------------------
The logical Z-basis (X-basis) input b = (b1, b2, b3, b4) is |0>^18 (|+>^18)
with the data qubits of prod_i Xbar_i^{b_i} (prod_i Zbar_i^{b_i}) flipped to
|1> (|->), i.e. the logical operators of main Eq. (1) (= SI Eq. (S9)) applied to |0000>_L
(|++++>_L) (`logical_input_flips`, `BENCHMARK_INPUTS`). All checks of the input
basis are then +1, and the gates map the input onto the outputs of ED Tab. 7
(`ideal_outputs`). Simulated data use random inputs (`ExperimentCircuit.sim_circuit`).

Contents
--------
  1. Code definition, qubit layout, logical operators, permutations
  2. Noise model (NoiseParams)
  3. Pauli helpers (data-qubit Pauli operators as integers)
  4. CircuitBuilder
  5. Experiment circuits: memory, transversal RB, M-memory, Auto/Fold
     benchmark, logical GHZ / Bell states
  6. DEM, raw-data conversion and sampling
  7. Logical actions and ideal outcomes (ED Tabs. 2-5, 7)
  8. Analysis helpers (fits)
  9. Code properties (GF(2) rank, distance)
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import asdict, dataclass, field, fields
from functools import cached_property
from typing import Callable, List, Optional, Tuple

import numpy as np
import stim

# 1. Code definition, qubit layout, logical operators, permutations
ELL, M = 3, 3
A_POLY = (1, 0, 2)   # A = x^a1 + y^a2 + y^a3 = x + 1 + y^2
B_POLY = (1, 0, 2)   # B = y^b1 + x^b2 + x^b3 = y + 1 + x^2
N2 = ELL * M         # 9 checks of each type, 9 L and 9 R data qubits
N_DATA = 2 * N2      # 18
NUM_LOGICAL = 4


def _shift(size, k):
    return np.roll(np.eye(size, dtype=np.uint8), k, axis=1)


_X = {i: np.kron(_shift(ELL, i), np.eye(M, dtype=np.uint8)) for i in range(ELL)}
_Y = {i: np.kron(np.eye(ELL, dtype=np.uint8), _shift(M, i)) for i in range(M)}
A1, A2, A3 = _X[A_POLY[0] % ELL], _Y[A_POLY[1] % M], _Y[A_POLY[2] % M]
B1, B2, B3 = _Y[B_POLY[0] % M], _X[B_POLY[1] % ELL], _X[B_POLY[2] % ELL]
A = (A1 + A2 + A3) % 2
B = (B1 + B2 + B3) % 2
HX_FULL = np.hstack([A, B]).astype(np.uint8)        # 9 x 18, row i = check Xi
HZ_FULL = np.hstack([B.T, A.T]).astype(np.uint8)    # 9 x 18, row i = check Zi
assert np.array_equal(HX_FULL, HZ_FULL)              # self-dual: Xi and Zi act on the same qubits

DATA_NAMES = [f"L{i}" for i in range(N2)] + [f"R{i}" for i in range(N2)]

# Logical operators (data-qubit indices: 0..8 = L0..L8, 9..17 = R0..R8), main Eq. (1) (= SI Eq. (S9))
INDEX_LX = [[0, 2, 4, 5, 6, 7], [1, 2, 3, 4, 6, 8], [0, 9, 10, 13, 15, 17], [2, 9, 11, 12, 16, 17]]
INDEX_LZ = [[0, 2, 3, 4, 8, 9], [0, 1, 4, 5, 6, 10], [9, 10, 12, 14, 16, 17], [10, 11, 12, 13, 15, 17]]
LX = np.zeros((NUM_LOGICAL, N_DATA), dtype=np.uint8)
LZ = np.zeros((NUM_LOGICAL, N_DATA), dtype=np.uint8)
for _k in range(NUM_LOGICAL):
    LX[_k, INDEX_LX[_k]] = 1
    LZ[_k, INDEX_LZ[_k]] = 1
assert not ((LX.astype(int) @ HZ_FULL.T) % 2).any() and not ((LZ.astype(int) @ HX_FULL.T) % 2).any()
assert np.array_equal((LX.astype(int) @ LZ.T.astype(int)) % 2, np.eye(NUM_LOGICAL, dtype=int))


def logical_input_flips(basis, b):
    """Input state of SI Sec. 2.2 for the logical basis state b = (b1, b2, b3, b4): 18 bits, 1 for
    the data qubits flipped from |0> to |1> (Z basis: support of prod_i Xbar_i^{b_i}) or from |+>
    to |-> (X basis: support of prod_i Zbar_i^{b_i}), with the representatives of main Eq. (1) (= SI Eq. (S9)).
    All checks of the input basis are +1 on this state."""
    assert basis in ("X", "Z")
    sup = INDEX_LX if basis == "Z" else INDEX_LZ
    v = np.zeros(N_DATA, dtype=np.uint8)
    for i, bi in enumerate(b):
        if int(bi):
            v[sup[i]] ^= 1
    return v


# BENCHMARK_INPUTS[basis][k]: input state of SI Sec. 2.2 for b = the binary digits of k (b1 most significant)
BENCHMARK_INPUTS = {basis: np.array([logical_input_flips(basis, [(k >> (NUM_LOGICAL - 1 - i)) & 1
                                                                 for i in range(NUM_LOGICAL)])
                                     for k in range(2 ** NUM_LOGICAL)], dtype=np.uint8)
                    for basis in ("X", "Z")}
for _basis in ("X", "Z"):   # code-space inputs: every check of the input basis is +1
    assert not ((BENCHMARK_INPUTS[_basis].astype(int) @ (HZ_FULL if _basis == "Z" else HX_FULL).T) % 2).any()

# Stim qubit indices (same as Exp_memory/exp_circuit.py):
#   X check i -> i, L data i -> 9 + i, R data i -> 18 + i, Z check i -> 27 + i.
DATA_L = list(range(N2, 2 * N2))
DATA_R = list(range(2 * N2, 3 * N2))
DATA = DATA_L + DATA_R
ANCILLA_OFFSET = 100   # ancillas that model p_check_misclassify, one per check per round

X_MEASURED = (0, 1, 2, 3, 4, 5, 7, 8)   # X6 is never measured (broken X6-L8 coupler)
Z_MEASURED = tuple(range(N2))
CHECK_NAMES = [f"X{i}" for i in X_MEASURED] + [f"Z{i}" for i in Z_MEASURED]   # raw-data column order
NUM_CHECKS = len(CHECK_NAMES)          # 17 checks per round in the raw data

# CZ schedule of SI Tab. S1 (layer t = 1..7; index 0 unused). Entries are directions:
# X checks: 0,1,2 = A1,A2,A3 (L data), 3,4,5 = B1,B2,B3 (R data);
# Z checks: 0,1,2 = B1^T,B2^T,B3^T (L data), 3,4,5 = A1^T,A2^T,A3^T (R data).
SX = ["idle", "idle", 1, 4, 3, 5, 0, 2]   # X checks: -, A2, B2, B1, B3, A1, A3
SZ = ["idle", 3, 5, 0, 1, 2, 4, "idle"]   # Z checks: A1^T, A3^T, B1^T, B2^T, B3^T, A2^T, -


def check_qubit(kind, i):
    """Stim qubit of check (kind, i), kind in {"X", "Z"}."""
    return i if kind == "X" else 3 * N2 + i


def data_qubit(k):
    """Stim qubit of data qubit k (0..8 = L0..L8, 9..17 = R0..R8)."""
    return N2 + k


def _neighbors():
    """Data neighbor (Stim qubit) of each check in each of the 6 CZ directions."""
    nbs = {}
    for i in range(N2):
        for d, mat in enumerate((A1, A2, A3)):
            nbs[(("X", i), d)] = N2 + int(np.flatnonzero(mat[i, :])[0])
        for d, mat in enumerate((B1, B2, B3)):
            nbs[(("X", i), 3 + d)] = 2 * N2 + int(np.flatnonzero(mat[i, :])[0])
        for d, mat in enumerate((B1, B2, B3)):
            nbs[(("Z", i), d)] = N2 + int(np.flatnonzero(mat[:, i])[0])
        for d, mat in enumerate((A1, A2, A3)):
            nbs[(("Z", i), 3 + d)] = 2 * N2 + int(np.flatnonzero(mat[:, i])[0])
    return nbs


NBS = _neighbors()


def check_support(kind, i):
    """Data-qubit indices (0..17) of check (kind, i)."""
    return sorted(int(q) for q in np.flatnonzero((HX_FULL if kind == "X" else HZ_FULL)[i]))


for _kind in "XZ":   # the schedule neighbors cover exactly the check supports
    for _i in range(N2):
        assert sorted(NBS[((_kind, _i), d)] - N2 for d in range(6)) == check_support(_kind, _i)

# Broken coupler (check qubit X6 - data qubit L8): no circuit may use it.
BROKEN_COUPLERS = {frozenset((check_qubit("X", 6), data_qubit(8)))}

# Monomials x^a y^b <-> index 3a + b (SI Sec. 1.2)
def mono(k):
    return divmod(int(k), M)


def mono_index(a, b):
    return (a % ELL) * M + (b % M)


def mono_mul(k, delta):
    """Index of (monomial k) * (monomial delta); delta = (a, b) for x^a y^b."""
    a, b = mono(k)
    return mono_index(a + delta[0], b + delta[1])


def shift_permutation(delta):
    """Data permutation of the shift automorphism Auto(x^a y^b): q(L;al) -> q(L;delta al),
    q(R;al) -> q(R;delta al). Returns perm with perm[k] = destination of data qubit k."""
    return [mono_mul(k, delta) if k < N2 else N2 + mono_mul(k - N2, delta) for k in range(N_DATA)]


def _auto_x_steps():
    """B-type length-2 walk of Auto(x), (B_i, B_j) = (B2, B3) (Methods: Shift automorphisms).
    Each step is a list of (data qubit, check qubit) SWAP pairs (Stim indices)."""
    x = (1, 0)
    step1 = [(data_qubit(al), check_qubit("Z", al)) for al in range(N2)]              # L(al) <-> Z(al)      (B2 edge)
    step1 += [(data_qubit(N2 + al), check_qubit("X", mono_mul(al, x))) for al in range(N2)]   # R(al) <-> X(al x) (B3)
    step2 = [(data_qubit(mono_mul(be, x)), check_qubit("Z", be)) for be in range(N2)]  # Z(be) <-> L(be x)    (B3 edge)
    step2 += [(data_qubit(N2 + be), check_qubit("X", be)) for be in range(N2)]         # X(be) <-> R(be)      (B2 edge)
    return [step1, step2]


AUTO_STEPS = {1: _auto_x_steps()}
AUTO_STEPS[2] = AUTO_STEPS[1][::-1]   # Auto(x^2): the same walk run backwards

# Fold tau (main Eq. (9) (fold_pairs)): check f -> (a_f, b_f), the pair q(L;a_f) <-> q(R;b_f)
FOLD_PAIRS = {0: (0, 1), 5: (5, 3), 7: (7, 8), 8: (2, 6), 1: (4, 2), 3: (6, 4)}
FOLD_TAU = list(range(N_DATA))
for _a, _b in FOLD_PAIRS.values():
    FOLD_TAU[_a], FOLD_TAU[N2 + _b] = N2 + _b, _a
FOLD_STEPS = [
    [p for f, (a, b) in sorted(FOLD_PAIRS.items())
     for p in ((data_qubit(a), check_qubit("Z", f)), (data_qubit(N2 + b), check_qubit("X", f)))],   # step 1
    [p for f, (a, b) in sorted(FOLD_PAIRS.items())
     for p in ((data_qubit(N2 + b), check_qubit("Z", f)), (data_qubit(a), check_qubit("X", f)))],   # step 2
]


def _is_tanner_edge(dq, cq):
    k = dq - N2
    if cq < N2:
        return bool(HX_FULL[cq, k])
    return bool(HZ_FULL[cq - 3 * N2, k])


for _steps in list(AUTO_STEPS.values()) + [FOLD_STEPS]:
    for _st in _steps:
        _qs = [q for p in _st for q in p]
        assert len(_qs) == len(set(_qs)), "SWAPs of one step must be disjoint"
        assert all(_is_tanner_edge(d, c) for d, c in _st), "walk uses a coupler that is not a Tanner edge"
        assert not any(frozenset(p) in BROKEN_COUPLERS for p in _st), "walk uses the broken X6-L8 coupler"


# 2. Noise model
@dataclass(frozen=True)
class NoiseParams:
    """Circuit-level Pauli noise. Defaults: the average calibration of Experiment_params/experiment setup.md
    (computed from Experiment_params/gate_readout_error.xlsx), the same as in Exp_memory. The
    readout errors of Experiment_params/experiment setup.md are split evenly between misclassification and readout:
    p_check_misclassify = p_check_readout = error_rate_check_meas / 2, p_data_misclassify =
    p_data_readout = error_rate_data_meas / 2.

      p_sq                DEPOLARIZE1 after a single-qubit-gate layer, on the qubits of the layer
                          (inside the QEC round the convention of Exp_memory is kept: the H layers
                          in the middle and at the end of the round charge every qubit); the
                          basis-change H of a product-state preparation and of an X-basis readout
                          are noiseless, as in Exp_memory
      p_cz                DEPOLARIZE2 after every CZ
      p_idle              DEPOLARIZE1 on qubits idling during a CZ layer
      p_check_misclassify flips only the recorded outcome of a check readout (the state is
                          restored through an ancilla, CX trick)
      p_check_readout     X_ERROR on a check qubit before its readout; flips the record AND the
                          state, and the flip persists (no reset)
      p_data_misclassify  flips only the recorded outcome of the final data readout (M(p))
      p_data_readout      X_ERROR on a data qubit before the final readout (record and state; for
                          the final readout the same effect as p_data_misclassify)
      p_DD                DEPOLARIZE1 on all data qubits while the check qubits are read out
                          (dynamical decoupling), before a round or a walk that follows a round,
                          and in the gate-benchmark reference, whose data are read after its
                          checks; not before the final data readout otherwise or a data-only gate
                          right before it (as Exp_memory)
      p_crosstalk         not modeled (a nonzero value is ignored, with a warning)
    """
    p_sq: float = 0.00092                # error_rate_H
    p_cz: float = 0.0105                 # error_rate_cz
    p_crosstalk: float = 0.0
    p_idle: float = 0.0029               # error_rate_idle
    p_check_misclassify: float = 0.01265  # error_rate_check_meas / 2
    p_check_readout: float = 0.01265      # error_rate_check_meas / 2
    p_data_misclassify: float = 0.0152    # error_rate_data_meas / 2
    p_data_readout: float = 0.0152        # error_rate_data_meas / 2
    p_DD: float = 0.0257                 # error_DD = 2.57 %

    def __post_init__(self):
        if self.p_crosstalk:
            warnings.warn("p_crosstalk is not modeled and is ignored", stacklevel=3)

    def to_dict(self):
        return asdict(self)


NOISELESS = NoiseParams(**{f.name: 0.0 for f in fields(NoiseParams)})


# 3. Pauli helpers: a data-qubit Pauli operator (up to sign) is the integer
#    x_bits | (z_bits << 18), bit k = data qubit k
_MASK = (1 << N_DATA) - 1


def pauli_key(x_support=(), z_support=()):
    key = 0
    for k in x_support:
        key ^= 1 << int(k)
    for k in z_support:
        key ^= 1 << (N_DATA + int(k))
    return key


def check_key(kind, i):
    s = check_support(kind, i)
    return pauli_key(s, ()) if kind == "X" else pauli_key((), s)


def key_to_str(key):
    x, z = key & _MASK, key >> N_DATA
    out = []
    for k in range(N_DATA):
        bx, bz = (x >> k) & 1, (z >> k) & 1
        if bx or bz:
            out.append("YXZ"[0 if bx and bz else (1 if bx else 2)] + DATA_NAMES[k])
    return " ".join(out) if out else "I"


def clifford_tableau(ops):
    """Stim tableau of a single-qubit Clifford given as Stim gate names in time order, e.g.
    ["X", "H", "S", "H"] (first acts first)."""
    t = stim.Tableau(1)
    for op in ops:
        t = t.then(stim.Tableau.from_named_gate(op))
    return t


def clifford_action(ops):
    """Action of a single-qubit Clifford (clifford_tableau) on Pauli types, ignoring signs:
    (x->x, x->z, z->x, z->z) bits."""
    t = clifford_tableau(ops)
    xo, zo = t.x_output(0)[0], t.z_output(0)[0]      # 0 = I, 1 = X, 2 = Y, 3 = Z
    return int(xo in (1, 2)), int(xo in (2, 3)), int(zo in (1, 2)), int(zo in (2, 3))


def is_diagonal(ops):
    """True for single-qubit Cliffords that map Z to +Z, i.e. Z rotations (I, Z, S, S^dag, ZS, ...):
    virtual-Z gates. X and Y map Z to -Z and are physical pulses."""
    return clifford_tableau(ops).z_output(0) == stim.PauliString("+Z")


def transversal_key(key, action):
    xx, xz, zx, zz = action
    x, z = key & _MASK, key >> N_DATA
    nx = (x if xx else 0) ^ (z if zx else 0)
    nz = (x if xz else 0) ^ (z if zz else 0)
    return nx | (nz << N_DATA)


def permute_key(key, perm):
    x, z = key & _MASK, key >> N_DATA
    nx = nz = 0
    for k in range(N_DATA):
        if (x >> k) & 1:
            nx |= 1 << perm[k]
        if (z >> k) & 1:
            nz |= 1 << perm[k]
    return nx | (nz << N_DATA)


def anticommutes(k1, k2):
    x1, z1, x2, z2 = k1 & _MASK, k1 >> N_DATA, k2 & _MASK, k2 >> N_DATA
    return (bin(x1 & z2).count("1") + bin(z1 & x2).count("1")) % 2 == 1


def logical_decomposition(key):
    """Logical content of a Pauli operator that commutes with all checks:
    (a, c) with P = X^a Z^c (up to stabilizers and sign); a_k = [P anticommutes with Zbar_k]."""
    a = tuple(int(anticommutes(key, pauli_key((), INDEX_LZ[k]))) for k in range(NUM_LOGICAL))
    c = tuple(int(anticommutes(key, pauli_key(INDEX_LX[k], ()))) for k in range(NUM_LOGICAL))
    return a, c


def solve_parity(basis_keys, target):
    """Smallest subset S of basis_keys with XOR(S) == target (exact Pauli equality, signs ignored).
    Returns a sorted list of indices, or None if target is not in the span."""
    pivots = {}                       # pivot bit -> (vector, combination mask)
    null = []                         # combination masks that XOR to zero
    for idx, v in enumerate(basis_keys):
        comb = 1 << idx
        while v:
            p = v.bit_length() - 1
            if p not in pivots:
                break
            pv, pc = pivots[p]
            v ^= pv
            comb ^= pc
        if v:
            pivots[v.bit_length() - 1] = (v, comb)
        else:
            null.append(comb)
    t, comb = target, 0
    while t:
        p = t.bit_length() - 1
        if p not in pivots:
            return None
        pv, pc = pivots[p]
        t ^= pv
        comb ^= pc
    if null:
        null = null[:12]              # bounds the search; these circuits have at most 3 null vectors
        best = comb
        for r in range(1, len(null) + 1):
            for sub in itertools.combinations(null, r):
                c2 = comb
                for s in sub:
                    c2 ^= s
                if bin(c2).count("1") < bin(best).count("1"):
                    best = c2
        comb = best
    return [i for i in range(len(basis_keys)) if (comb >> i) & 1]


# 4. CircuitBuilder
@dataclass
class _Parity:
    key: int          # data-qubit Pauli operator (current frame)
    recs: frozenset   # measurement records whose parity gives its value (relative to the reference)


@dataclass
class ExperimentCircuit:
    """A Stim circuit together with the information needed to use it on raw data.

    circuit      : noisy circuit with detectors and observables (DEM, conversion of raw data)
    sim_circuit  : the same circuit with a random input, for sampling (built on first use): a
                   uniformly random logical input of SI Sec. 2.2 for the gate benchmark, a
                   uniformly random product state for the other product-state experiments
                   (CircuitBuilder, randomize_input); `circuit` itself for fixed initial states
    num_init     : records of the virtual readout of the prepared product state (0 or 18)
    num_rounds   : rounds of check measurements (17 records each)
    detector_info: (layer, check) per detector; layer 1..R = rounds, R+1 = final data readout
    observables  : names of the observables (logical operators read out at the end)
    input_basis  : basis of the product-state input ("Z"/"X") or None
    readout_basis: basis of the final data readout
    """
    name: str
    circuit: stim.Circuit
    num_init: int
    num_rounds: int
    detector_info: List[Tuple[int, str]]
    observables: List[str]
    observable_supports: List[List[int]]
    input_basis: Optional[str]
    readout_basis: str
    meta: dict = field(default_factory=dict)
    sim_factory: Optional[Callable[[], stim.Circuit]] = field(default=None, repr=False)

    @cached_property
    def sim_circuit(self):
        return self.circuit if self.sim_factory is None else self.sim_factory()

    @property
    def num_measurements(self):
        return self.num_init + NUM_CHECKS * self.num_rounds + N_DATA

    @property
    def num_detectors(self):
        return len(self.detector_info)


class CircuitBuilder:
    """Builds a Stim circuit step by step and generates the detectors automatically.

    Parameters
    ----------
    noise        : NoiseParams
    exclude      : check names left out of the decoding (no detector uses them), e.g.
                   ("X6", "Z6") for the transversal-gate RB. X6 is never measured anyway.
    final_checks : "all" (default): the final data readout gives detectors for all 9 checks
                   of the readout type (X6 compared with a product of other X checks);
                   "measured": only for checks that are measured in the rounds
                   (as Exp_memory, where the final X6 parity is not used).
    use_x6_qubit : the X6 qubit takes part in a walk (Auto); it is reset at the start and
                   never measured.
    product_detectors : also add detectors for products of checks that are not fixed one by one
                   but whose product is (e.g. products of Z checks fixed by the Bell pairs of the
                   entangled-state preparation, Methods: Logical GHZ and Bell state preparation, or the relation X0 X1 X3 X5 X7 X8 = 1
                   among the random checks of round 1). Used for the entangled states, where they
                   matter; the product-state circuits leave them out as Exp_memory does (there they
                   are only the round-1 relations among the checks of the other basis, with a
                   negligible effect on decoding).
    randomize_input : sim_circuit only. True or "product": uniformly random product input
                   (X_ERROR/Z_ERROR 0.5 on every data qubit before the virtual readout of the
                   input); "logical": uniformly random logical input of SI Sec. 2.2 (the support
                   of each Xbar_i or Zbar_i flipped with probability 1/2, CORRELATED_ERROR).
    """

    def __init__(self, noise=NoiseParams(), exclude=(), final_checks="all", use_x6_qubit=False,
                 randomize_input=False, product_detectors=False):
        self.noise = noise
        self.product_detectors = product_detectors
        self.exclude = set(exclude)
        assert final_checks in ("all", "measured")
        self.final_checks = final_checks
        assert randomize_input in (False, True, "product", "logical")
        self.randomize_input = randomize_input
        self.c = stim.Circuit()
        self.xcheck = [check_qubit("X", i) for i in X_MEASURED]
        self.zcheck = [check_qubit("Z", i) for i in Z_MEASURED]
        self.extra = [check_qubit("X", 6)] if use_x6_qubit else []
        self.present = sorted(self.xcheck + DATA + self.zcheck + self.extra)
        self.num_meas = 0
        self.acc = {}                     # check qubit -> records giving its content (Z-basis value)
        self.initial: List[_Parity] = []  # parities fixed by the state preparation
        self.latest: Optional[List[_Parity]] = None   # check values of the last round
        self.rounds = 0
        self.num_init = 0
        self.input_basis = None
        self.detector_info = []
        self.detector_recs = []           # absolute records of every detector (same order)
        self.detector_is_product = []
        self.observables, self.observable_supports = [], []
        self.readout_basis = None
        self.log = []                     # human-readable list of steps

    # helpers
    def _record(self, n_rec):
        start = self.num_meas
        self.num_meas += n_rec
        return list(range(start, start + n_rec))

    def _rec_targets(self, recs):
        return [stim.target_rec(r - self.num_meas) for r in sorted(recs)]

    def _detector(self, recs, coords, info, product=False):
        self.c.append("DETECTOR", self._rec_targets(recs), coords)
        self.detector_info.append(info)
        self.detector_recs.append(frozenset(recs))
        self.detector_is_product.append(product)

    def _sq_layer(self, gate, qubits):
        if qubits:
            self.c.append(gate, qubits)
            self.c.append("DEPOLARIZE1", qubits, self.noise.p_sq)

    def _cz_layer(self, pairs):
        targets = [q for p in pairs for q in p]
        self.c.append("CZ", targets)
        self.c.append("DEPOLARIZE2", targets, self.noise.p_cz)
        busy = set(targets)
        idle = [q for q in self.present if q not in busy]
        if idle:
            self.c.append("I", idle)
            self.c.append("DEPOLARIZE1", idle, self.noise.p_idle)

    def _swap_layers(self, pairs):
        """Parallel SWAPs of (data, check) pairs, each as three CZ gates interleaved with Hadamards:
        SWAP(d, c) = CNOT(d->c) CNOT(c->d) CNOT(d->c) = [H_c] CZ [H_c H_d] CZ [H_d H_c] CZ [H_c]."""
        for d, c in pairs:
            assert frozenset((d, c)) not in BROKEN_COUPLERS, "the X6-L8 coupler is broken"
            assert d in self.present and c in self.present
        checks = [c for _, c in pairs]
        both = sorted({q for p in pairs for q in p})
        self.c.append("TICK")
        self._sq_layer("H", checks)
        self._cz_layer(pairs)
        self._sq_layer("H", both)
        self._cz_layer(pairs)
        self._sq_layer("H", both)
        self._cz_layer(pairs)
        self._sq_layer("H", checks)

    def _transport(self, fn):
        for par in self.initial:
            par.key = fn(par.key)
        if self.latest is not None:
            for par in self.latest:
                par.key = fn(par.key)

    def _solve(self, layer, target):
        """Records whose parity is the value of `target` as a product of the parities of `layer`
        (None if it is not such a product)."""
        sol = solve_parity([p.key for p in layer], target)
        if sol is None:
            return None
        recs = frozenset()
        for i in sol:
            recs ^= layer[i].recs
        return recs

    def _add_product_detectors(self, prev, unsolved, layer):
        """Detectors for products of the checks in `unsolved` (list of (name, key, value records),
        checks that `prev` does not fix one by one) whose product `prev` fixes. One detector per
        independent product, preferring products of few checks."""
        if not unsolved:
            return
        span = {}                                    # echelon basis of the keys of prev
        for par in prev:
            v = par.key
            while v and (v.bit_length() - 1) in span:
                v ^= span[v.bit_length() - 1]
            if v:
                span[v.bit_length() - 1] = v

        def residual(v):                             # canonical form of v modulo span(prev)
            r = 0
            while v:
                b = v.bit_length() - 1
                if b in span:
                    v ^= span[b]
                else:
                    r |= 1 << b
                    v ^= 1 << b
            return r

        piv, deps = {}, []                           # products (masks over unsolved) in span(prev)
        for j, (_, key, _) in enumerate(unsolved):
            v, m = residual(key), 1 << j
            while v and (v.bit_length() - 1) in piv:
                pv, pm = piv[v.bit_length() - 1]
                v, m = v ^ pv, m ^ pm
            if v:
                piv[v.bit_length() - 1] = (v, m)
            else:
                deps.append(m)
        if not deps:
            return
        if len(deps) > 12:
            raise RuntimeError("too many product detectors")
        allm = {0}
        for d in deps:
            allm |= {a ^ d for a in allm}
        chosen, ech = [], {}
        for m in sorted(allm - {0}, key=lambda a: (bin(a).count("1"), a)):   # lightest independent products
            v = m
            while v and (v.bit_length() - 1) in ech:
                v ^= ech[v.bit_length() - 1]
            if v:
                ech[v.bit_length() - 1] = v
                chosen.append(m)
        for m in chosen:
            members = [unsolved[j] for j in range(len(unsolved)) if (m >> j) & 1]
            key, recs = 0, frozenset()
            for _, k, y in members:
                key ^= k
                recs = recs ^ y
            sol = self._solve(prev, key)
            assert sol is not None
            recs = recs ^ sol
            if not recs:
                continue
            name = "*".join(nm for nm, _, _ in members)
            kinds = {nm[0] for nm, _, _ in members}
            self._detector(recs, [layer, {"X": 0, "Z": 1}[kinds.pop()] if len(kinds) == 1 else 2, -1],
                           (layer, name), product=True)

    # state preparation
    def prepare_product(self, basis):
        """Data qubits in a product state of `basis` (|0>/|1> or |+>/|->). The prepared bits are
        recorded by a noiseless virtual readout (18 records): in the experiment they are the
        `initial_state` columns of the raw data (for the gate benchmark, the inputs of SI Sec. 2.2,
        `logical_input_flips`)."""
        assert basis in ("X", "Z") and self.rounds == 0 and not self.initial
        self.input_basis = basis
        self.c.append("R", self.present)
        if basis == "X":
            self.c.append("H", DATA)
        if self.randomize_input == "logical":      # SI Sec. 2.2 inputs with a uniformly random b
            sup = INDEX_LX if basis == "Z" else INDEX_LZ
            tgt = stim.target_x if basis == "Z" else stim.target_z
            for s in sup:
                self.c.append("CORRELATED_ERROR", [tgt(data_qubit(k)) for k in s], 0.5)
        elif self.randomize_input:
            self.c.append("X_ERROR" if basis == "Z" else "Z_ERROR", DATA, 0.5)
        self.c.append("M" if basis == "Z" else "MX", DATA)
        recs = self._record(N_DATA)
        self.num_init = N_DATA
        for k in range(N_DATA):
            key = pauli_key((), [k]) if basis == "Z" else pauli_key([k], ())
            self.initial.append(_Parity(key, frozenset([recs[k]])))
        self.log.append(f"prepare product state ({basis} basis)")

    def prepare_entangled(self, plus=(), bell=()):
        """Fixed initial state of Methods: Logical GHZ and Bell state preparation: data qubits in |0>, `plus` (data indices) in |+>,
        and Bell pairs (|00>+|11>)/sqrt2 on (d1, d2) prepared through a helper check qubit h:
        Bell(h, d1), then SWAP(h, d2). `bell` = list of (h, d1, d2) with h a Stim check qubit.
        Bell(h, d1) = [H_h, H_d1] CZ [H_d1]; SWAP as in _swap_layers."""
        assert self.rounds == 0 and not self.initial
        for h, d1, d2 in bell:            # the helper check qubit must be coupled to both data qubits
            for d in (d1, d2):
                assert _is_tanner_edge(data_qubit(d), h), "Bell pair through a check qubit that is not coupled"
                assert frozenset((data_qubit(d), h)) not in BROKEN_COUPLERS, "the X6-L8 coupler is broken"
        self.c.append("R", self.present)
        h_layer = [data_qubit(k) for k in plus] + [h for h, _, _ in bell] + [data_qubit(d1) for _, d1, _ in bell]
        self.c.append("TICK")
        self._sq_layer("H", sorted(h_layer))
        if bell:   # afterwards the helper check qubits hold the |0> of d2 (no record)
            self._cz_layer([(data_qubit(d1), h) for h, d1, _ in bell])
            self._sq_layer("H", sorted(data_qubit(d1) for _, d1, _ in bell))
            self._swap_layers([(data_qubit(d2), h) for h, _, d2 in bell])
        paired = {d for _, d1, d2 in bell for d in (d1, d2)}
        for k in range(N_DATA):
            if k in plus:
                self.initial.append(_Parity(pauli_key([k], ()), frozenset()))
            elif k not in paired:
                self.initial.append(_Parity(pauli_key((), [k]), frozenset()))
        for _, d1, d2 in bell:
            self.initial.append(_Parity(pauli_key([d1, d2], ()), frozenset()))
            self.initial.append(_Parity(pauli_key((), [d1, d2]), frozenset()))
        self.log.append(f"prepare |+> on {[DATA_NAMES[k] for k in plus]}, Bell pairs "
                        f"{[(DATA_NAMES[d1], DATA_NAMES[d2]) for _, d1, d2 in bell]}, |0> elsewhere")

    # QEC round
    def qec_round(self):
        """One round of the syndrome extraction circuit (SI Tab. S1), X6 not measured, no reset;
        then the detectors of this round."""
        p = self.noise
        cyc = self.rounds
        all_checks = self.xcheck + self.zcheck
        c = self.c
        c.append("H", self.xcheck + DATA_L + self.zcheck)
        c.append("DEPOLARIZE1", self.xcheck + DATA_L + self.zcheck, p.p_sq)
        for t in range(1, 8):
            c.append("TICK")
            cz = []
            if SZ[t] != "idle":
                for i in Z_MEASURED:
                    cz += [NBS[(("Z", i), SZ[t])], check_qubit("Z", i)]
            if SX[t] != "idle":
                for i in X_MEASURED:                    # X6 skipped: its data neighbor idles
                    cz += [check_qubit("X", i), NBS[(("X", i), SX[t])]]
            c.append("CZ", cz)
            c.append("DEPOLARIZE2", cz, p.p_cz)
            busy = set(cz)
            idle = [q for q in DATA + self.zcheck + self.xcheck if q not in busy]
            if idle:
                c.append("I", idle)
                c.append("DEPOLARIZE1", idle, p.p_idle)
            if t in (2, 5):
                c.append("H", DATA)
                c.append("DEPOLARIZE1", self.xcheck + DATA + self.zcheck, p.p_sq)
        c.append("H", self.xcheck + DATA_L + self.zcheck)
        c.append("DEPOLARIZE1", self.xcheck + DATA + self.zcheck, p.p_sq)
        # readout: p_check_readout flips state and record (persists); p_check_misclassify only
        # the record
        anc = {q: ANCILLA_OFFSET + 2 * N_DATA * cyc + q for q in all_checks}
        to_anc = [t for q in all_checks for t in (q, anc[q])]
        c.append("R", [anc[q] for q in all_checks])
        c.append("X_ERROR", all_checks, p.p_check_readout)
        c.append("CX", to_anc)
        c.append("X_ERROR", all_checks, p.p_check_misclassify)
        c.append("M", all_checks)
        c.append("CX", to_anc)
        c.append("CX", [t for q in all_checks for t in (anc[q], q)])
        recs = self._record(len(all_checks))
        self.rounds += 1
        r = self.rounds

        prev = self.latest if self.latest is not None else self.initial
        new_layer, unsolved = [], []
        names = [("X", i) for i in X_MEASURED] + [("Z", i) for i in Z_MEASURED]
        for (kind, i), q, m in zip(names, all_checks, recs):
            y = frozenset([m]) ^ self.acc.get(q, frozenset())   # value of the check in this round
            self.acc[q] = frozenset([m])
            name = f"{kind}{i}"
            if name in self.exclude:
                continue
            key = check_key(kind, i)
            sol = self._solve(prev, key)
            if sol is not None:
                self._detector(y ^ sol, [r, 0 if kind == "X" else 1, i], (r, name))
            else:
                unsolved.append((name, key, y))
            new_layer.append(_Parity(key, y))
        if self.product_detectors:
            self._add_product_detectors(prev, unsolved, r)
        self.latest = new_layer
        self.log.append(f"QEC round {r}")

    def dd_wait(self):
        """Data qubits idle (dynamical decoupling) while the check qubits are read out."""
        self.c.append("DEPOLARIZE1", DATA, self.noise.p_DD)
        self.log.append("data idle during the check readout (p_DD)")

    # gates
    def transversal(self, ops):
        """The same single-qubit Clifford on all 18 data qubits; ops = Stim gate names in time
        order (first acts first), e.g. ["X", "H", "S", "H"]. Diagonal gates (I, Z, S, ...) are
        virtual-Z gates without noise; any other gate is one physical layer with p_sq."""
        ops = list(ops)
        for op in ops:
            self.c.append(op, DATA)
        if not is_diagonal(ops):
            self.c.append("DEPOLARIZE1", DATA, self.noise.p_sq)
        action = clifford_action(ops)
        self._transport(lambda key: transversal_key(key, action))
        self.log.append(f"transversal {''.join(ops) or 'I'}")

    def walk(self, steps, label="walk"):
        """Length-2 walk: each step is a list of parallel (data, check) SWAPs. Data and check-qubit
        contents are moved; the walk must bring every data content back to a data qubit."""
        content = {q: q for q in self.present}
        for st in steps:
            self._swap_layers(st)
            for d, cq in st:
                content[d], content[cq] = content[cq], content[d]
        perm = [None] * N_DATA                        # perm[k] = destination of data qubit k
        for q in DATA:
            src = content[q]
            assert src in DATA, f"{label}: a check-qubit content ends on data qubit {q}"
            perm[src - N2] = q - N2
        new_acc = {}
        for q in self.present:
            if q not in DATA:
                src = content[q]
                assert src not in DATA, f"{label}: a data content ends on check qubit {q}"
                new_acc[q] = self.acc.get(src, frozenset())
        self.acc = new_acc
        self._transport(lambda key: permute_key(key, perm))
        self.log.append(label)
        return perm

    def auto(self, power):
        """Auto(x^power), power in {1, 2}."""
        assert power in (1, 2)
        assert check_qubit("X", 6) in self.present, "Auto(x) needs use_x6_qubit=True"
        perm = self.walk(AUTO_STEPS[power], f"Auto(x^{power})" if power > 1 else "Auto(x)")
        assert perm == shift_permutation((power, 0))
        return perm

    def fold(self):
        """Fold(H) = Trans(H) P_tau: one walk through checks 0, 1, 3, 5, 7, 8, then H on all data."""
        perm = self.walk(FOLD_STEPS, "fold walk P_tau")
        assert perm == FOLD_TAU
        self.transversal(["H"])
        return perm

    # readout
    def readout(self, basis, observables):
        """Final readout of all data qubits in `basis`; detectors of the checks of that type and
        the observables. observables = list of (name, support) with support = data indices of a
        `basis`-type logical representative."""
        assert basis in ("X", "Z")
        p = self.noise
        c = self.c
        if basis == "X":
            c.append("H", DATA)
        # p_data_readout flips state and record, p_data_misclassify only the record
        c.append("X_ERROR", DATA, p.p_data_readout)
        if p.p_data_misclassify:
            c.append("M", DATA, p.p_data_misclassify)
        else:
            c.append("M", DATA)
        recs = self._record(N_DATA)
        r = self.rounds + 1
        prev = self.latest if self.latest is not None else self.initial
        idx = X_MEASURED if (basis == "X" and self.final_checks == "measured") else range(N2)
        unsolved = []
        for i in idx:
            name = f"{basis}{i}"
            if name in self.exclude:
                continue
            key = check_key(basis, i)
            y = frozenset(recs[k] for k in check_support(basis, i))
            sol = self._solve(prev, key)
            if sol is None:
                unsolved.append((name, key, y))
                continue
            self._detector(y ^ sol, [r, 0 if basis == "X" else 1, i], (r, name))
        if self.product_detectors:
            self._add_product_detectors(prev, unsolved, r)
        for k, (name, support) in enumerate(observables):
            key = pauli_key(support, ()) if basis == "X" else pauli_key((), support)
            sol = self._solve(self.initial, key)
            if sol is None:
                raise ValueError(f"observable {name} ({key_to_str(key)}) is not fixed by the initial state")
            y = frozenset(recs[q] for q in support)
            c.append("OBSERVABLE_INCLUDE", self._rec_targets(y ^ sol), k)
            self.observables.append(name)
            self.observable_supports.append(list(support))
        self.readout_basis = basis
        self.log.append(f"readout ({basis} basis)")

    def finish(self, name, meta=None, keep_detector=None) -> "ExperimentCircuit":
        circuit = self.c
        info = self.detector_info
        if any(self.detector_is_product):
            # A product detector is dropped only if the detectors before it (earlier layers and its
            # own) imply it; later layers never remove a detector of an earlier one. The final
            # layer can therefore repeat earlier detectors (e.g. the XOR of the final Z0, Z1, Z3,
            # Z5, Z7, Z8 equals the round-1 relation X0 X1 X3 X5 X7 X8): redundant detectors do
            # not change the decoding.
            ech, keep = {}, []

            def independent(recs):
                v = sum(1 << q for q in recs)
                while v:
                    b = v.bit_length() - 1
                    if b not in ech:
                        ech[b] = v
                        return True
                    v ^= ech[b]
                return False
            for recs, prod in zip(self.detector_recs, self.detector_is_product):   # time order
                keep.append(independent(recs) or not prod)
            circuit, info = _filter_detectors(circuit, info, keep)
        if keep_detector is not None:     # e.g. XZ decoding of the memory experiment
            circuit, info = _filter_detectors(circuit, info, keep_detector)
        return ExperimentCircuit(name=name, circuit=circuit, num_init=self.num_init,
                                 num_rounds=self.rounds, detector_info=list(info),
                                 observables=list(self.observables),
                                 observable_supports=[list(s) for s in self.observable_supports],
                                 input_basis=self.input_basis, readout_basis=self.readout_basis,
                                 meta=dict(meta or {}, steps=list(self.log), noise=self.noise.to_dict(),
                                           exclude=sorted(self.exclude)))


def _filter_detectors(circuit, info, keep):
    """Circuit without the detectors that `keep` rejects: keep = function of the detector info
    (layer, name), or a list of booleans (one per detector)."""
    flags = None if callable(keep) else list(keep)
    out, new_info, k = stim.Circuit(), [], 0
    for inst in circuit:
        if isinstance(inst, stim.CircuitInstruction) and inst.name == "DETECTOR":
            if (keep(info[k]) if flags is None else flags[k]):
                out.append(inst)
                new_info.append(info[k])
            k += 1
        else:
            out.append(inst)
    return out, new_info


def _build(make, randomize):
    """The experiment of make(False), for the DEM and the data conversion; with randomize, its
    sim_circuit is the circuit of make(True) (random input), built when it is first used."""
    exp = make(False)
    if randomize:
        exp.sim_factory = lambda: make(True).circuit
    return exp


# 5. Experiment circuits
def standard_observables(basis):
    """The four logical operators of `basis` with the representatives of main Eq. (1) (= SI Eq. (S9))."""
    sup = INDEX_LZ if basis == "Z" else INDEX_LX
    return [(f"{basis}{k + 1}", list(sup[k])) for k in range(NUM_LOGICAL)]


def memory_circuit(num_cycles, basis="Z", noise=NoiseParams(), decoding="XYZ", exclude=()):
    """Memory experiment (Exp_memory): product state -> N rounds -> data readout. With the
    defaults, the same DEM and detectors as Exp_memory/exp_circuit.py. decoding = "XYZ" (all
    detectors) or "XZ" (same-basis detectors only); exclude = checks left out of the decoding
    (e.g. ("Z6",) for a reference decoded like the transversal-gate RB)."""
    basis, decoding = basis.upper(), decoding.upper()
    assert num_cycles >= 1 and decoding in ("XYZ", "XZ")

    def make(randomize):
        b = CircuitBuilder(noise, exclude=exclude, final_checks="measured", randomize_input=randomize)
        b.prepare_product(basis)
        for j in range(num_cycles):
            b.qec_round()
            if j < num_cycles - 1:
                b.dd_wait()
        b.readout(basis, standard_observables(basis))
        keep = None if decoding == "XYZ" else (lambda d: d[1][0] == basis)
        return b.finish(f"memory_N{num_cycles}_{basis}_{decoding}",
                        dict(experiment="memory", N=num_cycles, basis=basis, decoding=decoding), keep)
    return _build(make, True)


RB_EXCLUDE = ("X6", "Z6")   # Experiment_params/experiment setup.md: X6 and Z6 are not used for decoding the transversal-gate RB


def rb_circuit(gates, recovery, noise=NoiseParams(), exclude=RB_EXCLUDE, input_basis="Z"):
    """Transversal-gate randomized benchmarking (Methods: Benchmarking of transversal logical gates):
    product state |0..0> -> 1 round -> m x [transversal gate g_k + 1 round] -> recovery gate
    -> data readout in the Z basis (no round after the recovery gate). gates = list of op lists
    (time order), recovery = op list (Exp_transversal/rand_sequence/rb_sequences.json)."""
    def make(randomize):
        b = CircuitBuilder(noise, exclude=exclude, randomize_input=randomize)
        b.prepare_product(input_basis)
        b.qec_round()
        for g in gates:
            b.dd_wait()
            b.transversal(g)
            b.qec_round()
        b.transversal(recovery)       # right before the final readout (no extra idle)
        b.readout(input_basis, standard_observables(input_basis))
        return b.finish(f"RB_m{len(gates)}", dict(experiment="rb", m=len(gates), gates=[list(g) for g in gates],
                                                   recovery=list(recovery)))
    return _build(make, True)


M_MEMORY_GATES = (["H", "S", "H"], ["X", "H", "S", "H"])   # C20 = sqrt(X) and C21 = its inverse


def m_memory_circuit(num_cycles, noise=NoiseParams(), exclude=RB_EXCLUDE, gates=M_MEMORY_GATES):
    """M-memory (Methods: Benchmarking of transversal logical gates): |0..0> -> 1 round -> HSH -> N rounds -> (HSH)^-1 -> Z readout."""
    def make(randomize):
        b = CircuitBuilder(noise, exclude=exclude, randomize_input=randomize)
        b.prepare_product("Z")
        b.qec_round()
        if num_cycles:
            b.dd_wait()
        b.transversal(gates[0])
        for j in range(num_cycles):
            b.qec_round()
            if j < num_cycles - 1:
                b.dd_wait()
        b.transversal(gates[1])       # right before the final readout (no extra idle)
        b.readout("Z", standard_observables("Z"))
        return b.finish(f"M_memory_N{num_cycles}", dict(experiment="m_memory", N=num_cycles,
                                                         gates=[list(g) for g in gates]))
    return _build(make, True)


GATES = ("ref", "auto_x", "auto_x2", "fold_H")


def gate_readout_basis(gate, input_basis):
    return input_basis if gate != "fold_H" else ("X" if input_basis == "Z" else "Z")


def gate_benchmark_circuit(gate, input_basis, noise=NoiseParams(), sim_inputs="logical"):
    """Benchmark of Auto(x), Auto(x^2), Fold(H) (Methods: Benchmarking of automorphism and fold-H gates): product state encoding a logical
    Z- or X-basis state (SI Sec. 2.2) -> 1 round -> data idle while the check qubits are read out
    (p_DD) -> gate -> data readout (input basis for the shift automorphisms, the other basis
    for Fold(H)). gate = "ref" is the reference without the gate: the same round and check
    readout, then the data readout. sim_inputs: inputs of sim_circuit, "logical" (default:
    uniformly random logical input of SI Sec. 2.2) or "product" (uniformly random product states;
    the expected outputs are then taken in the Pauli frame of each input and can differ from ED
    Tab. 7 for inputs outside the code space). The DEM and the data conversion do not depend on
    this choice."""
    assert gate in GATES and input_basis in ("X", "Z") and sim_inputs in ("logical", "product")
    out_basis = gate_readout_basis(gate, input_basis)

    def make(randomize):
        b = CircuitBuilder(noise, use_x6_qubit=gate.startswith("auto"),
                           randomize_input=sim_inputs if randomize else False)
        b.prepare_product(input_basis)
        b.qec_round()
        b.dd_wait()                   # checks read out before the gate (ref: before the data)
        if gate == "auto_x":
            b.auto(1)
        elif gate == "auto_x2":
            b.auto(2)
        elif gate == "fold_H":
            b.fold()
        b.readout(out_basis, standard_observables(out_basis))
        return b.finish(f"{gate}_{input_basis}", dict(experiment="gate", gate=gate, input_basis=input_basis,
                                                       readout_basis=out_basis))
    return _build(make, True)


# Entangled states (Methods: Logical GHZ and Bell state preparation, ED Tab. 5). Data indices: L0..L8 = 0..8, R0..R8 = 9..17.
_GHZ_PREP = dict(plus=(2, 7), bell=((check_qubit("Z", 6), 6, 0), (check_qubit("X", 5), 5, 4)))   # |+000>_L
_BELL_H_PREP = dict(plus=(2, 9 + 2), bell=((check_qubit("X", 2), 9 + 8, 9 + 0),
                                           (check_qubit("Z", 6), 9 + 3, 9 + 7)))               # |000+>_L
ENTANGLED_STATES = {
    # state: (preparation, gate, {readout basis: [(observable, support)]})
    "GHZ": (_GHZ_PREP, "trans_H", {
        "X": [("X2X3", [9 + 1, 9 + 2, 9 + 3, 9 + 4, 9 + 6, 9 + 8]), ("X3X4", [0, 1, 4, 5, 6, 9 + 1])],
        "Z": [("Z2Z3Z4", [0, 2, 4, 5, 6, 7])]}),
    "Bell_H": (_BELL_H_PREP, "trans_H", {
        "X": [("X1X2", [0, 1, 5, 6, 8, 9 + 0, 9 + 1, 9 + 3, 9 + 5, 9 + 6, 9 + 7, 9 + 8])],
        "Z": [("Z1Z2", [2, 9 + 0, 9 + 2, 9 + 3, 9 + 7, 9 + 8])]}),
    "Bell_auto": (_GHZ_PREP, "auto_x", {
        "X": [("X1X2", [0, 1, 3, 5, 7, 8])],
        "Z": [("Z1Z2", [0, 3, 4, 7, 8, 9 + 4])]}),
}


def entangled_state_circuit(state, readout_basis, noise=NoiseParams()):
    """Logical GHZ / Bell state (Methods: Logical GHZ and Bell state preparation; Benchmarking of logical GHZ and Bell states): fixed initial state -> 1 round -> gate
    (Trans(H) or Auto(x)) -> immediate data readout in `readout_basis`. The observables are the
    logical stabilizers of ED Tab. 5 that this readout gives; ideally all are +1."""
    prep, gate, obs = ENTANGLED_STATES[state]

    def make(_randomize):
        b = CircuitBuilder(noise, use_x6_qubit=(gate == "auto_x"), product_detectors=True)
        b.prepare_entangled(**prep)
        b.qec_round()
        if gate == "trans_H":
            b.transversal(["H"])      # data-only gate right before the readout (no extra idle)
        else:
            b.dd_wait()               # the walk needs the check qubits: wait for their readout
            b.auto(1)
        b.readout(readout_basis, obs[readout_basis])
        return b.finish(f"{state}_{readout_basis}", dict(experiment="entangled", state=state, gate=gate,
                                                          readout_basis=readout_basis))
    return _build(make, False)


# 6. DEM, raw-data conversion and sampling
@dataclass
class DemMatrices:
    dem: stim.DetectorErrorModel
    check_matrix: object        # scipy.sparse, detectors x error mechanisms
    observables_matrix: object  # scipy.sparse, observables x error mechanisms
    error_priors: np.ndarray


def build_dem(exp: ExperimentCircuit) -> DemMatrices:
    """Detector error model and check matrices (relay_bp.stim.CheckMatrices) of an experiment.

    Note: CheckMatrices.from_dem merges error mechanisms with identical detector sets and keeps the
    last observable-flip pattern seen for each detector set. On d_circ = 1 entangled-state circuits
    (which contain undetected single-fault logical errors and multiple observable patterns per
    detector set), --decoder auto uses the exact DEM lookup table directly on `dem`; if Relay-BP is
    explicitly requested on such a circuit, each merged detector column is assigned its most probable
    observable-flip pattern."""
    from scipy.sparse import csc_matrix
    from relay_bp.stim import CheckMatrices

    dem = exp.circuit.detector_error_model()
    cm = CheckMatrices.from_dem(dem)
    obs_mat = cm.observables_matrix
    if exp.meta.get("experiment") == "entangled":
        by_det = {}
        for inst in dem.flattened():
            if inst.type != "error":
                continue
            p = float(inst.args_copy()[0])
            if p <= 0.0:
                continue
            ds = tuple(sorted(t.val for t in inst.targets_copy() if t.is_relative_detector_id()))
            ls = tuple(sorted(t.val for t in inst.targets_copy() if t.is_logical_observable_id()))
            if ds:
                lmap = by_det.setdefault(ds, {})
                prev = lmap.get(ls, 0.0)
                lmap[ls] = prev * (1.0 - p) + (1.0 - prev) * p
        if any(len(lmap) > 1 for lmap in by_det.values()):
            chk = cm.check_matrix.tocsc()
            rows, cols = [], []
            for j in range(chk.shape[1]):
                ds = tuple(int(r) for r in chk.indices[chk.indptr[j]:chk.indptr[j + 1]])
                lmap = by_det.get(ds)
                if lmap:
                    best_ls = max(lmap.items(), key=lambda kv: kv[1])[0]
                    for r in best_ls:
                        rows.append(r)
                        cols.append(j)
            obs_mat = csc_matrix((np.ones(len(rows), dtype=obs_mat.dtype), (rows, cols)),
                                 shape=obs_mat.shape)
    return DemMatrices(dem, cm.check_matrix, obs_mat, np.asarray(cm.error_priors, dtype=np.float64))


def raw_to_measurements(exp: ExperimentCircuit, check_readouts, final_state, initial_state=None):
    """Raw readouts -> Stim measurement record (shots x num_measurements, bool), in the order
    [initial_state (product-state inputs only), check_readouts, final_state]."""
    chk = np.asarray(check_readouts, dtype=np.uint8)
    fin = np.asarray(final_state, dtype=np.uint8)
    if fin.ndim != 2 or fin.shape[1] != N_DATA:
        raise ValueError(f"{exp.name}: final_state must be shots x 18 (L0..L8, R0..R8), got {fin.shape}")
    n_shots = fin.shape[0]
    if chk.ndim != 2 or chk.shape != (n_shots, NUM_CHECKS * exp.num_rounds):
        raise ValueError(f"{exp.name}: check_readouts must be shots x (17 x rounds) = {n_shots} x "
                         f"{NUM_CHECKS * exp.num_rounds} (rounds 1..{exp.num_rounds}, checks "
                         f"{' '.join(CHECK_NAMES)}), got {chk.shape}")
    parts = []
    if exp.num_init:
        if initial_state is None:
            raise ValueError(f"{exp.name}: initial_state is needed (product-state input)")
        ini = np.asarray(initial_state, dtype=np.uint8)
        if ini.shape != (n_shots, N_DATA):
            raise ValueError(f"{exp.name}: initial_state must be shots x 18, got {ini.shape}")
        parts.append(ini)
    parts += [chk, fin]
    meas = np.concatenate(parts, axis=1)
    assert meas.shape[1] == exp.num_measurements
    if meas.size and meas.max() > 1:
        raise ValueError("readouts must be 0/1 (remove leakage shots first)")
    return meas.astype(bool)


def raw_to_detectors(exp: ExperimentCircuit, check_readouts, final_state, initial_state=None):
    """Raw readouts -> (detection events, observable flips), both uint8, with the circuit's own
    measurements-to-detections converter. observable flip = measured logical value xor the
    value expected from the input (0 = no logical error)."""
    meas = raw_to_measurements(exp, check_readouts, final_state, initial_state)
    conv = exp.circuit.compile_m2d_converter()
    det, obs = conv.convert(measurements=meas, separate_observables=True)
    return det.astype(np.uint8), obs.astype(np.uint8)


def sample_raw(exp: ExperimentCircuit, shots, seed=None):
    """Simulated raw data in the experimental format, from the noisy circuit (with a random
    input where the experiment has a product-state input, see ExperimentCircuit.sim_circuit).
    Returns dict(initial_state, check_readouts, final_state) of uint8 arrays (initial_state is
    None for fixed initial states)."""
    meas = exp.sim_circuit.compile_sampler(seed=seed).sample(shots).astype(np.uint8)
    ni = exp.num_init
    return dict(initial_state=meas[:, :ni] if ni else None,
                check_readouts=meas[:, ni:ni + NUM_CHECKS * exp.num_rounds],
                final_state=meas[:, ni + NUM_CHECKS * exp.num_rounds:])


def input_logical_bits(initial_state, basis):
    """Logical input of product states: parities of the initial state on the standard
    representatives (Zbar_k for Z-basis inputs, Xbar_k for X-basis inputs), shots x 4."""
    L = LZ if basis == "Z" else LX
    return ((np.asarray(initial_state, dtype=np.int64) @ L.T.astype(np.int64)) % 2).astype(np.uint8)


def input_check_syndrome(initial_state, basis):
    """Values of the 9 checks of the input basis on product-state inputs (shots x 9, 1 = -1).
    All zero for the inputs of SI Sec. 2.2; a nonzero row is an input outside the code space,
    whose ideal outputs after Auto(x), Auto(x^2) or Fold(H) can differ from ED Tab. 7."""
    H = HZ_FULL if basis == "Z" else HX_FULL
    return ((np.asarray(initial_state, dtype=np.int64) @ H.T.astype(np.int64)) % 2).astype(np.uint8)


def circuit_distance(circuit, max_degree=6):
    """Circuit-level distance: weight of the smallest undetectable logical error found by stim's
    heuristic search (search_for_undetectable_logical_errors; error mechanisms with more than
    max_degree detectors are skipped). For the circuits of this repository it agrees with an exact
    minimization (MIP) over the full detector error model."""
    errs = circuit.search_for_undetectable_logical_errors(
        dont_explore_detection_event_sets_with_size_above=max_degree,
        dont_explore_edges_with_degree_above=max_degree,
        dont_explore_edges_increasing_symptom_degree=False,
        canonicalize_circuit_errors=True)
    return len(errs)


# 7. Logical actions and ideal outcomes
def logical_action_of_data_map(fn):
    """Logical action of a data-qubit Clifford given as a map on Pauli keys (ignoring signs):
    dict 'X1'..'Z4' -> (a, c) bit tuples with image = X^a Z^c."""
    out = {}
    for k in range(NUM_LOGICAL):
        out[f"X{k + 1}"] = logical_decomposition(fn(pauli_key(INDEX_LX[k], ())))
        out[f"Z{k + 1}"] = logical_decomposition(fn(pauli_key((), INDEX_LZ[k])))
    return out


def gate_data_map(gate):
    """Pauli-key map of a gate on the data qubits: 'trans_H', 'trans_S' (signs ignored),
    'auto_x', 'auto_x2', 'fold_H'."""
    if gate == "trans_H":
        act = clifford_action(["H"])
        return lambda key: transversal_key(key, act)
    if gate == "trans_S":
        act = clifford_action(["S"])
        return lambda key: transversal_key(key, act)
    if gate in ("auto_x", "auto_x2"):
        perm = shift_permutation((1 if gate == "auto_x" else 2, 0))
        return lambda key: permute_key(key, perm)
    if gate == "fold_H":
        act = clifford_action(["H"])
        return lambda key: transversal_key(permute_key(key, FOLD_TAU), act)
    raise ValueError(gate)


def ideal_outputs(gate, input_basis, b):
    """Ideal logical outcomes t = T_U(b) of ED Tab. 7 (the inputs and outputs are the
    standard logical operators; the input is in the +1 eigenspace of all checks of the input
    basis, as the inputs of SI Sec. 2.2)."""
    b = np.asarray(b, dtype=np.uint8)
    if gate == "ref":
        return b.copy()
    out_basis = gate_readout_basis(gate, input_basis)
    # value of the output operator O on U|b> = value of U^-1 O U on |b>, with
    # Auto(x)^-1 = Auto(x^2) and Fold(H)^-1 = Fold(H)
    inv = {"auto_x": "auto_x2", "auto_x2": "auto_x", "fold_H": "fold_H"}[gate]
    fn_inv = gate_data_map(inv)
    t = np.zeros(NUM_LOGICAL, dtype=np.uint8)
    for k in range(NUM_LOGICAL):
        key = pauli_key(INDEX_LX[k], ()) if out_basis == "X" else pauli_key((), INDEX_LZ[k])
        a, c = logical_decomposition(fn_inv(key))
        coeff = c if input_basis == "Z" else a
        other = a if input_basis == "Z" else c
        assert not any(other), "output operator is not of the input type"
        t[k] = sum(coeff[j] * b[j] for j in range(NUM_LOGICAL)) % 2
    return t


SUBSETS = [tuple(s) for r in range(1, NUM_LOGICAL + 1) for s in itertools.combinations(range(1, NUM_LOGICAL + 1), r)]


def subset_name(S, kind="Z"):
    return "".join(f"{kind}{i}" for i in S)


def parity_expectation(errors, S):
    """<P_S> = 1 - 2 Pr(odd number of logical errors on S), errors = shots x observables (0/1),
    S = 1-based observable indices, and its binomial error. In the error, Pr = k/n is replaced by
    (k + 1/2)/(n + 1) so that it never vanishes (the fits weight every point by 1/error^2)."""
    e = np.asarray(errors, dtype=np.uint8)
    par = np.bitwise_xor.reduce(e[:, [i - 1 for i in S]], axis=1)
    n = len(par)
    ps = (par.sum() + 0.5) / (n + 1)
    return 1.0 - 2.0 * par.mean(), 2.0 * np.sqrt(ps * (1 - ps) / max(n, 1))


def error_pattern_counts(errors):
    """Number of shots with each pattern of logical errors (shots x 4 -> 16 counts; pattern
    index = sum_k e_k 2^(k-1)). The 16 counts determine all 15 parities (parities_from_counts)."""
    e = np.asarray(errors, dtype=np.int64)
    return np.bincount(e @ (1 << np.arange(e.shape[1])), minlength=1 << e.shape[1])


def parities_from_counts(counts, subsets=None):
    """<P_S> for the subsets S (default: SUBSETS) from the 16 error-pattern counts."""
    counts = np.asarray(counts, dtype=float)
    pat = np.arange(len(counts))
    out = []
    for S in (SUBSETS if subsets is None else subsets):
        mask = sum(1 << (i - 1) for i in S)
        odd = np.array([bin(int(p) & mask).count("1") % 2 for p in pat], dtype=bool)
        out.append(1.0 - 2.0 * counts[odd].sum() / counts.sum())
    return np.array(out)


def h_image_subset(S):
    """Trans(H) maps Zbar_S to Xbar_{S'} (ED Tab. 2); returns S'."""
    act = logical_action_of_data_map(gate_data_map("trans_H"))
    a = np.zeros(NUM_LOGICAL, dtype=int)
    for i in S:
        ai, ci = act[f"Z{i}"]
        assert not any(ci)
        a ^= np.array(ai)
    return tuple(int(k) + 1 for k in np.flatnonzero(a))


# 8. Analysis helpers
def k_to_one(p, k):
    return 1 - (1 - p) ** (1 / k)


def T_physical(T1, T_phi):
    return 3 / 2 * (1 / ((1 / T1) + (1 / T_phi)))


def T_logical(pz, px, cycle_time):
    return 3 * cycle_time / (4 * (pz + px))


def fit_logical_error(P_L, t, t_curve):
    """Fit log(1 - P_L(t)) = log B + t log A (unweighted least squares) to the block logical error
    P_L(t) of the 4 logical qubits. Returns (error per logical qubit per cycle k_to_one(1 - A, 4),
    its standard error (NaN for two points), fitted curve 1 - B A^t on t_curve)."""
    y = np.log(1 - np.asarray(P_L, dtype=float))
    if len(y) > 2:
        (log_A, log_B), cov = np.polyfit(t, y, 1, cov=True)
        sigma = np.sqrt(cov[0, 0])
    else:
        (log_A, log_B), sigma = np.polyfit(t, y, 1), np.nan
    A, B, k = np.exp(log_A), np.exp(log_B), NUM_LOGICAL
    return k_to_one(1 - A, k), sigma * A ** (1 / k) / k, 1 - B * A ** np.asarray(t_curve, dtype=float)


def fit_exponential(t, y, sigma=None):
    """Weighted least-squares fit y = A f^t. Returns (A, f, sigma_A, sigma_f)."""
    from scipy.optimize import curve_fit

    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    s = None if sigma is None else np.maximum(np.asarray(sigma, dtype=float), 1e-12)
    pos = y > 0
    if pos.sum() >= 2:
        lf, la = np.polyfit(t[pos], np.log(y[pos]), 1)
        p0 = (np.exp(la), np.exp(lf))
    else:
        p0 = (max(y[0], 1e-3), 0.9)
    popt, pcov = curve_fit(lambda tt, a, f: a * f ** tt, t, y, p0=p0, sigma=s,
                           absolute_sigma=sigma is not None, maxfev=20000)
    perr = np.sqrt(np.clip(np.diag(pcov), 0, None))
    return float(popt[0]), float(popt[1]), float(perr[0]), float(perr[1])


# 9. Code properties
def gf2_reduce(M):
    """Row echelon form over GF(2). Returns (rank, reduced matrix, C) with C @ M = reduced matrix."""
    M = (np.asarray(M, dtype=np.uint8) & 1).copy()
    C = np.eye(M.shape[0], dtype=np.uint8)
    r = 0
    for c in range(M.shape[1]):
        if r == M.shape[0]:
            break
        piv = np.flatnonzero(M[r:, c])
        if piv.size == 0:
            continue
        p = r + piv[0]
        M[[r, p]], C[[r, p]] = M[[p, r]], C[[p, r]]
        rows = np.flatnonzero(M[:, c])
        rows = rows[rows != r]
        M[rows] ^= M[r]
        C[rows] ^= C[r]
        r += 1
    return r, M, C


def gf2_rank(M):
    """Rank over GF(2)."""
    return gf2_reduce(M)[0] if len(M) else 0
