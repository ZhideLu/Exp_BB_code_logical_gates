"""Classical fidelities of Auto(x) and Auto(x^2), from decoding_results/summary_{tag}.json written by
decode_experiment.py, and of the reference, from ../Exp_reference/decoding_results/summary_{tag}.json:

  F_mu(s) = p_mu(s) / p_{ref,mu}(s)  for each input s and basis mu in {Z, X},
  F_g = mean over all 32 basis inputs of F_mu(s),   eps_g = 1 - F_g^(1/4),

with p_mu(s) = Pr(all four logical outputs = T_U(s)) and T_U(s) the ideal output.
Also reported before decoding (raw); uncertainties are binomial standard errors propagated over inputs.

Usage:
    python analyze_fidelity.py                 # tag exp
    python analyze_fidelity.py --tag sim2000   # the reference must have the same tag (or --ref-tag)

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
    ap.add_argument("--ref-results-dir", default=ex.REF_RESULTS_DIR, help="decoded reference")
    ap.add_argument("--ref-tag", default=None, help="tag of the reference (default: --tag)")
    return ap.parse_args()


def main():
    args = parse_args()
    ref, ref_path = gb.load_reference(args.ref_results_dir, args.ref_tag or args.tag)
    out = gb.analyze(pl.load_summary(args.results_dir, args.tag), ex.GATES, args.tag, ref,
                     os.path.relpath(ref_path, HERE) if ref else None)
    gb.write_fidelity(out, ex.GATES, args.results_dir, plot=False)


if __name__ == "__main__":
    main()
