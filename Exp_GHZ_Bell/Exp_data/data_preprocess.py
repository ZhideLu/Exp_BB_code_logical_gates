"""Convert the raw readouts of the logical GHZ / Bell state experiments into detection events and
logical-stabilizer flips with the measurements-to-detections converter of the experimental circuit
(../../LG_BB_codes.py), so the detectors are exactly those of the detector error model used by
../decode_experiment.py. decode_experiment.py does the same automatically; this script is only
needed to look at the preprocessed data.

Input : {state}_{basis}.mat in this folder (state = GHZ, Bell_H; basis = X or Z = readout basis);
        {name}_*.mat files of one dataset are concatenated. Format: README.md
Output: syndrome/{name}_syndrome.mat

Usage:
    python data_preprocess.py                       # every dataset found in this folder
    python data_preprocess.py -i <input_dir> -o <output_dir>

Detectors (check qubits are not reset; the value of a check in the single round is its readout):
  round 1        : the checks and products of checks whose value is fixed by the initial state
                   (|0>, |+> and the Bell pairs): Z5, Z6 and e.g. Z1*Z3, Z0*Z1*Z2 for |+000>_L;
                   Z4, Z6 and e.g. Z1*Z5, Z3*Z7, Z0*Z8 for |000+>_L; X0*X1*X3*X5*X7*X8
  final readout  : the checks of the readout basis computed from the data qubits, compared with the
                   checks of round 1 mapped through Trans(H) (X <-> Z on the same support), X6
                   replaced by a product of other X checks
Observables: the measured logical stabilizers (parity of the final readout on their data qubits);
their ideal value is +1, so logical_flip = 1 means the stabilizer was measured as -1.
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "..")]
import experiments as ex
import exp_pipeline as pl


def main():
    ap = argparse.ArgumentParser(description="Raw readouts -> detection events and logical-stabilizer flips")
    ap.add_argument("-i", "--input-dir", default=HERE)
    ap.add_argument("-o", "--output-dir", default=os.path.join(HERE, "syndrome"))
    args = ap.parse_args()
    names = ex.available(ex.all_names(), args.input_dir)
    if not names:
        raise SystemExit(f"no {{GHZ,Bell_H}}_{{X,Z}} raw data in {args.input_dir}")
    os.makedirs(args.output_dir, exist_ok=True)
    for name in names:
        files = ex.raw_files(name, args.input_dir)
        out = pl.preprocess_to_file(ex.circuit(name), files, os.path.join(args.output_dir, f"{name}_syndrome.mat"))
        frac = pl.detection_fraction_per_layer(out)
        vals = 1 - 2 * out["logical_flip"].mean(axis=0)
        print(f"{name:8s} shots={out['detectors'].shape[0]:6d}  detectors={out['detectors'].shape[1]:3d}  "
              f"detection prob per layer=[{', '.join(f'{p:.3f}' for p in frac.values())}]  raw "
              + ", ".join(f"<{o}>={v:+.3f}" for o, v in zip(out["observable_names"], vals)), flush=True)


if __name__ == "__main__":
    main()
