"""Convert the raw readouts of the Fold(H) benchmark into detection events and logical flips with the
measurements-to-detections converter of its circuit (../../LG_BB_codes.py), so the detectors are
exactly those of the detector error model used by ../decode_experiment.py. decode_experiment.py
does the same automatically; this script is only needed to look at the preprocessed data.

Input : foldh_b{b}_prepZ_roX.mat, foldh_b{b}_prepX_roZ.mat in this folder (one file per input;
        README.md)
Output: syndrome/{name}_syndrome.mat

Usage:
    python data_preprocess.py                       # every dataset found in this folder
    python data_preprocess.py -i <input_dir> -o <output_dir>

Detectors (check qubits are not reset; the value of a check in the single round is its readout):
  round 1        : checks of the input basis compared with the prepared product state
  final readout  : checks of the readout basis from the data qubits compared with round 1 mapped
                   through Fold(H): checks 0, 1, 3, 5, 7, 8 to the same checks of the input basis,
                   checks 2, 4, 6 to the products of the checks {2,5,8}, {1,4,7}, {0,3,6}; X6 is
                   replaced by a product of other X checks
Observables: the four logical operators of the readout basis xor their values in the input
(logical_flip = 1 means a logical error).
"""

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "..")]
import experiments as ex
import exp_pipeline as pl
import gate_benchmark as gb


def main():
    ap = argparse.ArgumentParser(description="Raw readouts -> detection events and logical flips")
    ap.add_argument("-i", "--input-dir", default=HERE)
    ap.add_argument("-o", "--output-dir", default=os.path.join(HERE, "syndrome"))
    args = ap.parse_args()
    names = ex.available(ex.all_names(), args.input_dir)
    unused = gb.unused_files(ex.all_names(), args.input_dir)
    if unused:
        print(f"{len(unused)} .mat files belong to no dataset (not used): {', '.join(unused[:6])}"
              f"{' ...' if len(unused) > 6 else ''}", flush=True)
    if not names:
        raise SystemExit(f"no raw data in {args.input_dir}")
    os.makedirs(args.output_dir, exist_ok=True)
    for name in names:
        files = ex.raw_files(name, args.input_dir)
        out = pl.preprocess_to_file(ex.circuit(name), files, os.path.join(args.output_dir, f"{name}_syndrome.mat"))
        frac = pl.detection_fraction_per_layer(out)
        inputs = len({gb.input_label(b) for b in out["input_bits"]})
        layers = ", ".join(f"{p:.3f}" for p in frac.values())
        print(f"{name:10s} files={len(files):2d}  shots={out['detectors'].shape[0]:6d}  inputs={inputs:2d}  "
              f"detectors={out['detectors'].shape[1]:3d}  detection prob per layer=[{layers}]  "
              f"raw logical flip rate={np.round(out['logical_flip'].mean(axis=0), 3).tolist()}", flush=True)
        outside = int((1 - out["input_in_code_space"]).sum())
        if outside:
            print(f"  warning: {outside} shots have an input outside the code space", flush=True)


if __name__ == "__main__":
    main()
