"""Decode the benchmark of fold-H: fold_H_Z and fold_H_X (16 logical inputs each), 1 QEC cycle,
fold-H, immediate readout of all data qubits in the complementary basis (experiments.py).

For every dataset with raw data:
  1. preprocess the raw data (-> Exp_data/syndrome/{name}_syndrome.mat) with the circuit of
     experiments.py, unless this was already done for the same raw files;
  2. build the circuit-level detector error model (DEM) of the same circuit;
  3. decode: --decoder auto (default) uses the exact maximum-likelihood lookup table of the DEM
     (at most 22 detectors + observables); --decoder relay: Relay-BP, then the exact MIP decoder for
     the shots on which Relay-BP did not converge;
  4. store the predicted logical flips (decoding_results/{tag}/{name}_decoded.mat).
Then decoding_results/summary_{tag}.json lists for every dataset and input the shots, how many give
all four logical outputs correctly (after decoding and raw) and the counts of the 16 output
patterns, which analyze_fidelity.py turns into per-input reference-normalized fidelities F_mu(s),
their 32-input mean F_g, and per-logical-qubit error eps_g = 1 - F_g^(1/4).

Usage:
    python decode_experiment.py                      # fold_H_Z, fold_H_X
    python decode_experiment.py --bases Z
    python decode_experiment.py --simulate 2000      # simulated raw data, same pipeline
    python decode_experiment.py --max-shots 200      # quick test (tag exp_first200)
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
    ap.add_argument("--bases", default="Z,X", help="input bases")
    pl.add_run_args(ap, HERE, results="decoding_results", seed=20261022)
    return ap.parse_args()


def main():
    args = parse_args()
    gb.decode(args, HERE, ex.names(bases=pl.parse_choices(args.bases, ex.BASES, "bases")))


if __name__ == "__main__":
    main()
