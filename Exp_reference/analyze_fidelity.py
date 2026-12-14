"""Classical fidelities of the reference, from decoding_results/summary_{tag}.json written by
decode_experiment.py:

  F_Z = mean over the 16 Z-basis inputs b of Pr(all four logical outputs = b),  F_X likewise,

after decoding and before decoding (raw); the errors are binomial, propagated over the inputs.
Exp_automorphism and Exp_fold normalize their per-input success probabilities against these values
to obtain F_g and eps_g = 1 - F_g^(1/4).

Usage:
    python analyze_fidelity.py                 # tag exp
    python analyze_fidelity.py --tag sim2000

Outputs (decoding_results/): fidelity_{tag}.json
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import experiments as ex
import exp_pipeline as pl
import gate_benchmark as gb


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="exp")
    ap.add_argument("--results-dir", default=os.path.join(HERE, "decoding_results"))
    return ap.parse_args()


def main():
    args = parse_args()
    out = gb.analyze(pl.load_summary(args.results_dir, args.tag), ex.GATES, args.tag)
    gb.write_fidelity(out, ex.GATES, args.results_dir, plot=False)


if __name__ == "__main__":
    main()
