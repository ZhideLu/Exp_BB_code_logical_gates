"""Decode the logical GHZ and Bell state experiments on the [[18,4,4]] BB code:
GHZ = Trans(H)|+000>_L and Bell_H = Trans(H)|000+>_L, each read out in the X and in the Z basis
right after the gate (experiments.py).

For every dataset {state}_{basis} with raw data:
  1. preprocess the raw data (Exp_data/{name}.mat -> Exp_data/syndrome/{name}_syndrome.mat) with
     the circuit of experiments.py, unless this was already done for the same raw files;
  2. build the circuit-level detector error model (DEM) of the same circuit;
  3. decode: with --decoder auto (default) the DEM of a single QEC round is small enough (at most
     22 detectors + observables) for the exact maximum-likelihood decoder, a lookup table of the
     most likely logical correction for every syndrome (exp_pipeline.ml_lookup_table);
     --decoder relay: Relay-BP, then the exact MIP decoder for the shots on which Relay-BP did not
     converge;
  4. store the predicted flips of the logical stabilizers (decoding_results/{tag}/{name}_decoded.mat).
decoding_results/summary_{tag}.json then gives, for every dataset, the expectation value of every measured
logical stabilizer and the probability that all of them are +1 in a shot (after decoding and raw),
which analyze_states.py turns into the fidelity bounds.

Usage:
    python decode_experiment.py                         # all states, both readout bases
    python decode_experiment.py --states GHZ --bases X
    python decode_experiment.py --simulate 5000         # simulated raw data, same pipeline
    python decode_experiment.py --max-shots 200         # quick test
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


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--states", default=",".join(ex.STATES), help="comma-separated: GHZ, Bell_H")
    ap.add_argument("--bases", default="X,Z", help="readout bases")
    pl.add_run_args(ap, HERE, results="decoding_results", seed=20261023)
    return ap.parse_args()


def stabilizer_stats(errors, names):
    """<S_k> = 1 - 2 Pr(S_k measured as -1), the product of each pair, and Pr(all +1). In the binomial
    errors Pr = k/n is replaced by (k + 1/2)/(n + 1), so that they never vanish
    (LG_BB_codes.parity_expectation)."""
    e = np.asarray(errors, dtype=np.uint8)
    n = e.shape[0]
    out = {nm: [float(v) for v in lg.parity_expectation(e, (k + 1,))] for k, nm in enumerate(names)}
    for i in range(len(names)):            # products of measured stabilizers (e.g. X2X4 = X2X3 . X3X4)
        for j in range(i + 1, len(names)):
            out[f"{names[i]}*{names[j]}"] = [float(v) for v in lg.parity_expectation(e, (i + 1, j + 1))]
    k_all = int((~np.any(e, axis=1)).sum())
    p = (k_all + 0.5) / (n + 1)
    return out, [k_all / n, float(np.sqrt(p * (1 - p) / n))]


def main():
    args = parse_args()
    tag, raw_dir = pl.setup_run(args, HERE)
    names = ex.names(pl.parse_choices(args.states, ex.STATES, "states"),
                     pl.parse_choices(args.bases, ex.BASES, "bases"))
    if not args.simulate:
        have = ex.available(names, raw_dir)
        missing = [n for n in names if n not in have]
        if missing and not args.allow_missing:
            raise SystemExit(f"missing raw data in {raw_dir} for: {', '.join(missing)}")
        if missing:
            print(f"no raw data for {', '.join(missing)} (skipped)", flush=True)
        if not have:
            raise SystemExit(f"no raw data for the selected datasets in {raw_dir}")
        names = have
    decoded = pl.run_datasets(names, ex.circuit, args, tag, raw_dir)

    entries = {}
    for name, c in decoded.items():
        obs_names = list(ex.circuit(name).observables)
        s = pl.summarize_decoded(c)
        s.update(ex.parse(name))
        s["observables"] = obs_names
        s["stabilizers"], s["p_all"] = stabilizer_stats(pl.logical_errors(c), obs_names)
        s["stabilizers_raw"], s["p_all_raw"] = stabilizer_stats(c["obs_true"], obs_names)
        entries[name] = s
        print(f"  {name:12s} shots={s['shots']:6d}  " + ", ".join(
            f"<{o}>={s['stabilizers'][o][0]:+.4f} (raw {s['stabilizers_raw'][o][0]:+.4f})" for o in obs_names)
            + f"  Pr(all +1)={s['p_all'][0]:.4f}", flush=True)
    pl.save_summary(args.results_dir, tag, entries, ex.circuit, "analyze_states.py",
                    args=args, raw_dir=raw_dir, raw_files_fn=lambda n: ex.raw_files(n, raw_dir))


if __name__ == "__main__":
    main()
