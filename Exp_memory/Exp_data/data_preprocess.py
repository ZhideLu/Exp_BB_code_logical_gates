"""Convert the raw readouts of the [[18,4,4]] BB-code memory experiment into
stabilizer values, syndromes (detection events), and logical-qubit readouts.

Input : {N}cycle_merged_{X|Z}.mat in this folder
        (variables: initial_state, check_readouts, final_state)
Output: <output_dir>/{N}cycle_{X|Z}_syndrome.mat
        (default output_dir: the syndrome/ subfolder of this folder)

Usage:
    python data_preprocess.py                       # process all files in this folder
    python data_preprocess.py -i <input_dir> -o <output_dir>

Processing (m_j = raw check readout of round j, j = 1..N, with m_0 = 0):
  1. Undo the accumulation. Check qubits are not reset between rounds, so
         y_j = m_j XOR m_{j-1}                        (j = 1..N)
  2. Add the first and last stabilizer layers from the data qubits
     (defined only for checks of the same basis as the experiment):
         y_0     = H . initial_state   (mod 2)
         y_{N+1} = H . final_state     (mod 2)
  3. The syndrome is the difference of adjacent stabilizer layers:
         z_j = y_j XOR y_{j-1}                        (j = 1..N+1)
     Expanded: z_1 = m_1 ^ y_0, z_2 = m_2, z_j = m_j ^ m_{j-2} (3 <= j <= N),
     z_{N+1} = y_{N+1} ^ m_N ^ m_{N-1}.
  4. Logical qubits (LZ_k for Z-basis runs, LX_k for X-basis runs, k = 0..3):
         logical_readout = L . final_state,  logical_initial = L . initial_state,
         logical_flip    = logical_readout XOR logical_initial

The flat `detectors` array lists all defined syndrome bits round by round
(first layer: same-basis checks; rounds 2..N: all 17 checks; last layer:
same-basis checks); within each layer the checks follow the standard order
X0 X1 X2 X3 X4 X5 X7 X8 Z0 ... Z8.
"""

import argparse
import glob
import os
import re

import numpy as np
from scipy.io import loadmat, savemat

# Code definition: l = m = 3, A = x + 1 + y^2, B = y + 1 + x^2,
# HX = [A | B], HZ = [B^T | A^T]
ELL, M = 3, 3
_x = {i: np.kron(np.roll(np.eye(ELL, dtype=int), i, axis=1), np.eye(M, dtype=int)) for i in range(ELL)}
_y = {i: np.kron(np.eye(ELL, dtype=int), np.roll(np.eye(M, dtype=int), i, axis=1)) for i in range(M)}
A = (_x[1] + _y[0] + _y[2]) % 2
B = (_y[1] + _x[0] + _x[2]) % 2
HX = np.hstack([A, B])          # 9 x 18, row i = Xi
HZ = np.hstack([B.T, A.T])      # 9 x 18, row i = Zi

DATA_NAMES = [f"L{i}" for i in range(9)] + [f"R{i}" for i in range(9)]
REMOVED_X = [6]                 # X6 is not measured
X_INDEX = [i for i in range(9) if i not in REMOVED_X]
Z_INDEX = list(range(9))
CHECK_NAMES = [f"X{i}" for i in X_INDEX] + [f"Z{i}" for i in Z_INDEX]
CHECK_MATRIX = np.vstack([HX[X_INDEX], HZ[Z_INDEX]]).astype(np.uint8)   # 17 x 18, rows follow CHECK_NAMES
N_CHECK = len(CHECK_NAMES)      # 17
N_DATA = len(DATA_NAMES)        # 18

# Logical operators (supports as data-qubit column indices, 0 = L0, 9 = R0)
INDEX_LX = [[0, 2, 4, 5, 6, 7], [1, 2, 3, 4, 6, 8], [0, 9, 10, 13, 15, 17], [2, 9, 11, 12, 16, 17]]
INDEX_LZ = [[0, 2, 3, 4, 8, 9], [0, 1, 4, 5, 6, 10], [9, 10, 12, 14, 16, 17], [10, 11, 12, 13, 15, 17]]


def _support_matrix(index_list):
    L = np.zeros((len(index_list), N_DATA), dtype=np.uint8)
    for k, cols in enumerate(index_list):
        L[k, cols] = 1
    return L


LX = _support_matrix(INDEX_LX)
LZ = _support_matrix(INDEX_LZ)

# Sanity checks: CSS condition, logicals commute with stabilizers, LX_i . LZ_j = delta_ij
assert not ((HX @ HZ.T) % 2).any()
assert not ((LX.astype(int) @ HZ.T) % 2).any() and not ((LZ.astype(int) @ HX.T) % 2).any()
assert np.array_equal((LX.astype(int) @ LZ.T.astype(int)) % 2, np.eye(4, dtype=int))


def _parity(bits, supports):
    """bits: (n, 18) in {0,1}; supports: (k, 18) in {0,1}. Returns the (n, k) parities."""
    return ((bits.astype(np.int64) @ supports.T.astype(np.int64)) % 2).astype(np.uint8)


def preprocess(initial_state, check_readouts, final_state, basis):
    """Convert the raw readouts of one file into stabilizers / syndromes / detectors / logical readouts."""
    assert basis in ("X", "Z")
    init = np.asarray(initial_state, dtype=np.uint8)
    final = np.asarray(final_state, dtype=np.uint8)
    raw = np.asarray(check_readouts, dtype=np.uint8)
    n = init.shape[0]
    assert raw.shape[0] == n and final.shape[0] == n
    assert init.shape[1] == N_DATA and final.shape[1] == N_DATA
    assert raw.shape[1] % N_CHECK == 0
    for arr in (init, raw, final):
        assert arr.size == 0 or arr.max() <= 1, "readouts must be 0/1"
    N = raw.shape[1] // N_CHECK

    same_basis = np.array([name[0] == basis for name in CHECK_NAMES])   # (17,)
    m = raw.reshape(n, N, N_CHECK)                                       # m[shot, round, check]

    # 1. Undo the accumulation: y_j = m_j ^ m_{j-1}
    y_cycles = m.copy()
    y_cycles[:, 1:, :] ^= m[:, :-1, :]

    # 2. First and last layers from the data qubits; undefined for opposite-basis checks (set to 0)
    y_init = _parity(init, CHECK_MATRIX)
    y_final = _parity(final, CHECK_MATRIX)
    y_init[:, ~same_basis] = 0
    y_final[:, ~same_basis] = 0
    stabilizer = np.concatenate([y_init[:, None, :], y_cycles, y_final[:, None, :]], axis=1)  # (n, N+2, 17)

    stabilizer_mask = np.ones((N + 2, N_CHECK), dtype=bool)
    stabilizer_mask[0, ~same_basis] = False
    stabilizer_mask[-1, ~same_basis] = False

    # 3. Syndrome: difference of adjacent stabilizer layers
    syndrome = stabilizer[:, 1:, :] ^ stabilizer[:, :-1, :]           # (n, N+1, 17)
    syndrome_mask = stabilizer_mask[1:] & stabilizer_mask[:-1]
    syndrome[:, ~syndrome_mask] = 0

    # Flat detector vector: boolean indexing flattens row-major (round by round, checks in CHECK_NAMES order)
    detectors = syndrome[:, syndrome_mask]                             # (n, D)

    # 4. Logical qubits
    L = LZ if basis == "Z" else LX
    logical_readout = _parity(final, L)
    logical_initial = _parity(init, L)
    logical_flip = logical_readout ^ logical_initial

    return {
        "cycle_num": N,
        "basis": basis,
        "stabilizer": stabilizer,
        "stabilizer_mask": stabilizer_mask.astype(np.uint8),
        "syndrome": syndrome,
        "syndrome_mask": syndrome_mask.astype(np.uint8),
        "detectors": detectors,
        "logical_readout": logical_readout,
        "logical_initial": logical_initial,
        "logical_flip": logical_flip,
        "logical_ops": L,
        "check_matrix": CHECK_MATRIX,
        "check_names": np.array(CHECK_NAMES, dtype=object),
        "data_names": np.array(DATA_NAMES, dtype=object),
    }


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Raw readouts -> stabilizers / syndromes / logical readouts")
    ap.add_argument("-i", "--input-dir", default=here, help="folder containing {N}cycle_merged_{X|Z}.mat")
    ap.add_argument("-o", "--output-dir", default=os.path.join(here, "syndrome"), help="output folder")
    args = ap.parse_args()

    pattern = re.compile(r"^(\d+)cycle_merged_([XZ])\.mat$")
    files = sorted((int(mt[1]), mt[2], f) for f in glob.glob(os.path.join(args.input_dir, "*cycle_merged_*.mat"))
                   if (mt := pattern.match(os.path.basename(f))))
    if not files:
        raise SystemExit(f"no *cycle_merged_*.mat found in {args.input_dir}")
    os.makedirs(args.output_dir, exist_ok=True)

    for N, basis, f in files:
        d = loadmat(f)
        out = preprocess(d["initial_state"], d["check_readouts"], d["final_state"], basis)
        assert out["cycle_num"] == N, f"{f}: number of rounds in file name does not match the data"

        out_path = os.path.join(args.output_dir, f"{N}cycle_{basis}_syndrome.mat")
        savemat(out_path, out, do_compression=True)

        # Summary: mean detection probability of same-basis checks per layer, raw (undecoded) logical flip rate
        syn = out["syndrome"]
        same = out["stabilizer_mask"][0].astype(bool)                  # checks of the run's basis
        per_layer = [syn[:, j, same].mean() for j in range(syn.shape[1])]
        print(f"{os.path.basename(out_path):24s} shots={syn.shape[0]:6d}  detectors={out['detectors'].shape[1]:3d}  "
              f"detection prob per layer=[{', '.join(f'{p:.3f}' for p in per_layer)}]  "
              f"raw logical flip rate={np.round(out['logical_flip'].mean(axis=0), 3).tolist()}")


if __name__ == "__main__":
    main()
