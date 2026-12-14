"""Decode the transversal-gate experiments on the [[18,4,4]] BB code (Methods: Benchmarking of transversal logical gates): randomized
benchmarking (RB), the M-memory and the Z- and X-basis memory references, all with X6 and Z6 left
out of the detectors. Datasets and raw data: experiments.py (RB_m{m}_seq{s} from Exp_data/a, one
file per sequence, after the label check; M_memory_N* from Exp_data/b; memory_{Z|X}_* from
Exp_data/c). RB data whose labels do not match the sequences are left out with a message
(experiments.check_rb_files).

For every dataset that has raw data:
  1. preprocess the raw data (-> Exp_data/syndrome/{name}_syndrome.mat) with the circuit of
     experiments.py, unless this was already done for the same raw files;
  2. build the circuit-level detector error model (DEM) of the same circuit;
  3. decode with Relay-BP in parallel, checkpointed batches, then the exact MIP decoder for the
     shots on which Relay-BP did not converge (../bb_cascade_decoder.py, as Exp_memory;
     --decoder relay, the default for all datasets);
  4. store the predicted logical flips (decoding_results/{tag}/{name}_decoded.mat).
Then decoding_results/summary_{tag}.json lists for every dataset the shots, the block failure rate, the
expectation values <Zbar_S> of the 15 logical parities (after decoding, and raw) and the counts of
the 16 patterns of logical errors, which analyze_rb.py fits and resamples.

Usage:
    python decode_experiment.py                          # RB, M-memory, Z and X memory (Exp_data/a, b, c)
    python decode_experiment.py --experiments mmem,memory
    python decode_experiment.py --experiments rb --m 1,2 --seqs 0-4
    python decode_experiment.py --workers 100 --chunk 5000   # many-core server
    python decode_experiment.py --simulate 1000          # simulated raw data, same pipeline
    python decode_experiment.py --max-shots 200 --experiments mmem   # quick test (tag exp_first200)
"""

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import experiments as ex
import exp_pipeline as pl
import LG_BB_codes as lg

EXPERIMENTS = ("rb", "mmem", "memory")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments", default="rb,mmem,memory",
                    help="comma-separated: rb, mmem (M-memory), memory (Z and X references, Exp_data/c)")
    ap.add_argument("--m", default="1-5", help="RB sequence lengths (default: the measured ones)")
    ap.add_argument("--seqs", default="0-19", help="RB sequence ids (e.g. 0-19 or 0,3,5)")
    ap.add_argument("--N", default="1-5", help="M-memory: number of rounds between the two gates")
    ap.add_argument("--memory-N", default="2-6", help="memory: number of rounds")
    ap.add_argument("--memory-bases", default="ZX", help="bases of memory (Exp_data/c): Z, X or ZX")
    pl.add_run_args(ap, HERE, results="decoding_results", seed=20261021, default_decoder="relay")
    return ap.parse_args()


def dataset_list(experiments, m, seqs, N, memory_N, memory_bases):
    """Names of the selected datasets (arguments as on the command line, e.g. m = "1-5")."""
    exps = pl.parse_choices(experiments, EXPERIMENTS, "experiments")
    names = []
    try:
        if "rb" in exps:
            names += ex.rb_names(pl.parse_ints(m), set(pl.parse_ints(seqs)))
        if "mmem" in exps:
            names += ex.mmem_names(pl.parse_ints(N))
        if "memory" in exps:
            names += ex.memory_names(pl.parse_ints(memory_N), "".join(b for b in "ZX" if b in memory_bases.upper()))
    except ValueError as e:      # not an integer, or an m without RB sequences
        raise SystemExit(e)
    return names


def parity_table(errors, kind):
    """<P_S> (S = 15 nonempty subsets) from per-shot logical errors (shots x 4)."""
    out = {}
    for S in lg.SUBSETS:
        v, s = lg.parity_expectation(errors, S)
        out[lg.subset_name(S, kind)] = [float(v), float(s)]
    return out


def main():
    args = parse_args()
    tag, raw_dir = pl.setup_run(args, HERE)
    names = dataset_list(args.experiments, args.m, args.seqs, args.N, args.memory_N, args.memory_bases)
    if not args.simulate:
        report = []
        have = ex.available(names, raw_dir, report)
        for msg in report:
            print(msg, flush=True)
        missing = [n for n in names if n not in have]
        if missing and not args.allow_missing:
            raise SystemExit(f"missing or invalid raw data in {raw_dir} for {len(missing)} selected dataset(s): "
                             f"{', '.join(missing[:8])}{' ...' if len(missing) > 8 else ''}")
        if missing:
            print(f"no usable raw data for {len(missing)} of the selected datasets (skipped): "
                  f"{', '.join(missing[:6])}{' ...' if len(missing) > 6 else ''}", flush=True)
        if not have:
            raise SystemExit(f"no raw data for the selected datasets in {raw_dir}")
        names = have
    decoded = pl.run_datasets(names, ex.circuit, args, tag, raw_dir, lambda name: ex.raw_files(name, raw_dir))

    entries = {}
    for name, c in decoded.items():
        kind = "X" if ex.parse(name).get("basis") == "X" else "Z"
        s = pl.summarize_decoded(c)
        err = pl.logical_errors(c)
        s["parities"] = parity_table(err, kind)
        s["parities_raw"] = parity_table(c["obs_true"], kind)
        s["error_pattern_counts"] = lg.error_pattern_counts(err).tolist()   # for the bootstrap of analyze_rb.py
        s.update(ex.parse(name))
        s["rounds"] = ex.num_rounds(name)
        entries[name] = s
        print(f"  {name:18s} shots={s['shots']:6d}  block failure={s['P_fail']:.4f}  per logical qubit="
              f"{np.round(s['per_observable_error'], 4).tolist()}", flush=True)
    pl.save_summary(args.results_dir, tag, entries, ex.circuit, "analyze_rb.py",
                    args=args, raw_dir=raw_dir, raw_files_fn=lambda name: ex.raw_files(name, raw_dir))


if __name__ == "__main__":
    main()
