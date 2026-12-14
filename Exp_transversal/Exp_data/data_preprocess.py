"""Convert the raw readouts of the transversal-gate experiments (RB, M-memory and the memory
references) into detection events and logical flips. The conversion uses the measurements-to-
detections converter of the experimental circuit (../../LG_BB_codes.py), so the
detectors are exactly those of the detector error model used by decode_experiment.py.
decode_experiment.py does the same automatically; this script is only needed to look at the
preprocessed data on their own.

Input : the raw data of this folder (layout: {a,b,c}/README.md and ../experiments.py):
          a/{R}cycle_m{m}_seq{s}.mat      -> RB_m{m}_seq{s:02d} (one file per sequence, R = m + 1), after
                                             the label check (wrong labels: left out, with a message)
          b/{R}cycle_merged_Z.mat         -> M_memory_N{R-1}
          c/{R}cycle_merged_{Z|X}.mat     -> memory_{Z|X}_N{R}
          {name}.mat or {name}_*.mat      -> {name} (e.g. RB_m3_seq07.mat)
Output: syndrome/{name}_syndrome.mat

Usage:
    python data_preprocess.py                       # every dataset found in this folder
    python data_preprocess.py -i <input_dir> -o <output_dir>

Detectors (check qubits are not reset; y_j = m_j xor m_{j-1} is the value of a check in round j):
  round 1          : checks of the preparation basis (except X6, Z6) compared with the prepared
                     product state
  round j >= 2     : each check (except X6, Z6) compared with the check values of round j-1
                     transformed by the transversal gate between the rounds (e.g. after HSH a Z
                     check is compared with the product of the X and Z checks on its support)
  final readout    : checks of the readout basis (except X6, Z6) from the data qubits, compared with
                     the last round transformed by the gate before the readout
Observables: the four logical operators of the readout basis xor their values in the prepared
state (logical_flip = 1 means a logical error on that logical qubit).
"""

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "..")]
import experiments as ex
import exp_pipeline as pl


def main():
    ap = argparse.ArgumentParser(description="Raw readouts -> detection events and logical flips")
    ap.add_argument("-i", "--input-dir", default=HERE)
    ap.add_argument("-o", "--output-dir", default=os.path.join(HERE, "syndrome"))
    args = ap.parse_args()
    names = ex.available(ex.all_names(), args.input_dir)
    if not names:
        raise SystemExit(f"no raw data in {args.input_dir}")
    os.makedirs(args.output_dir, exist_ok=True)
    for name in names:
        files = ex.raw_files(name, args.input_dir)
        out = pl.preprocess_to_file(ex.circuit(name), files, os.path.join(args.output_dir, f"{name}_syndrome.mat"))
        frac = pl.detection_fraction_per_layer(out)
        print(f"{name:20s} shots={out['detectors'].shape[0]:6d}  detectors={out['detectors'].shape[1]:3d}  "
              f"detection prob per layer=[{', '.join(f'{p:.3f}' for p in frac.values())}]  "
              f"raw logical flip rate={np.round(out['logical_flip'].mean(axis=0), 3).tolist()}", flush=True)


if __name__ == "__main__":
    main()
