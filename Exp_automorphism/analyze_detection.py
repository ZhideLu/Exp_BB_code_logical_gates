"""Detection probabilities of Auto(x) and Auto(x^2) and of the reference, compared with the noise model of the
decoder. No decoding is needed.

For every dataset the raw readouts are converted into detection events with its circuit
(experiments.py), and the probability of every detector is computed:
  round 1        checks of the input basis vs the prepared product state; the same circuit with
                 and without the gate, so a difference to the reference is a difference between
                 the runs
  final readout  checks of the readout basis from the data qubits vs round 1 mapped through the
                 gate; the difference to the reference is the detection added by the gate
The reference (../Exp_reference/Exp_data) has the same input basis. The noise model (dashes in the
figure, "model" in the JSON) gives the exact detection probabilities of the detector error model
of the decoder.

Usage:
    python analyze_detection.py                  # every dataset with raw data
    python analyze_detection.py --no-model       # without the noise model

Outputs (detection_results/): detection_{tag}.json, fig_detection_{tag}.pdf
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import experiments as ex
import gate_benchmark as gb


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=ex.RAW_DIR)
    ap.add_argument("--ref-raw-dir", default=ex.REF_RAW_DIR, help="raw data of the reference")
    ap.add_argument("--results-dir", default=os.path.join(HERE, "detection_results"),
                    help="output folder (default: detection_results/)")
    ap.add_argument("--tag", default="exp")
    ap.add_argument("--no-model", action="store_true", help="no comparison with the noise model")
    ap.add_argument("--no-plot", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    out = gb.detection_analysis(ex.GATES, args.raw_dir, args.ref_raw_dir, with_model=not args.no_model)
    if not any(st["gate"] != "ref" for st in out["datasets"].values()):
        raise SystemExit(f"no raw data in {args.raw_dir}")
    gb.write_detection(out, args.results_dir, args.tag, plot=not args.no_plot)


if __name__ == "__main__":
    main()
