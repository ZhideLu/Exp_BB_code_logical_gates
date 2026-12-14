"""Logical stabilizers and fidelity bounds of the logical GHZ and Bell states, from
decoding_results/summary_{tag}.json written by decode_experiment.py.

For each state, p_X (p_Z) is the probability that all logical stabilizers measured with the X (Z)
readout are +1 in a shot:
  GHZ    p_X = Pr(Xbar2Xbar3 = Xbar3Xbar4 = +1) = (1 + <X2X3> + <X3X4> + <X2X4>) / 4,
         p_Z = (1 + <Zbar2Zbar3Zbar4>) / 2
  Bell   p_X = (1 + <Xbar1Xbar2>) / 2,  p_Z = (1 + <Zbar1Zbar2>) / 2
and the fidelity of the logical qubits that form the state is bounded by
  p_X + p_Z - 1 <= F <= min(p_X, p_Z).
A lower bound above 1/2 certifies logical entanglement (Bell) or genuine three-partite logical
entanglement (GHZ). The two settings are independent measurements, so their errors add in quadrature.
The same quantities are also given before decoding (raw).

Usage:
    python analyze_states.py                 # tag exp
    python analyze_states.py --tag sim5000

Outputs (decoding_results/): states_analysis_{tag}.json
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import experiments as ex
import exp_pipeline as pl


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="exp")
    ap.add_argument("--results-dir", default=os.path.join(HERE, "decoding_results"))
    return ap.parse_args()


def analyze(summary, tag):
    out = {"tag": tag, "states": {}}
    for state in ex.STATES:
        sx, sz = summary.get(f"{state}_X"), summary.get(f"{state}_Z")
        st = {}
        for key, sfx in (("decoded", ""), ("raw", "_raw")):
            r = {}
            for s, basis in ((sx, "X"), (sz, "Z")):
                if s is None:
                    continue
                r[f"p_{basis}"], r[f"p_{basis}_err"] = s["p_all" + sfx]
                r[f"stabilizers_{basis}"] = s["stabilizers" + sfx]
            if "p_X" in r and "p_Z" in r:
                err = float(np.hypot(r["p_X_err"], r["p_Z_err"]))
                r.update(F_lower=r["p_X"] + r["p_Z"] - 1, F_lower_err=err, F_upper=min(r["p_X"], r["p_Z"]),
                         F_upper_err=r["p_X_err"] if r["p_X"] <= r["p_Z"] else r["p_Z_err"],
                         entangled_sigma=(r["p_X"] + r["p_Z"] - 1.5) / err if err > 0 else float("inf"))
            st[key] = r
        st["shots"] = {b: s["shots"] for s, b in ((sx, "X"), (sz, "Z")) if s is not None}
        out["states"][state] = st
    return out


def print_table(out):
    print(f"[{out['tag']}] logical stabilizers (decoded; raw in brackets) and fidelity bounds")
    for state, st in out["states"].items():
        d, r = st["decoded"], st["raw"]
        print(f"\n{ex.STATE_LABELS[state]}   shots {st['shots']}")
        for basis in ("X", "Z"):
            for nm, (v, e) in d.get(f"stabilizers_{basis}", {}).items():
                rv = r[f"stabilizers_{basis}"][nm][0]
                print(f"  <{nm}> = {v:+.4f} ± {e:.4f}   [{rv:+.4f}]")
            if f"p_{basis}" in d:
                print(f"  p_{basis} = {d[f'p_{basis}']:.4f} ± {d[f'p_{basis}_err']:.4f}   [{r[f'p_{basis}']:.4f}]")
        if "F_lower" in d:
            verdict = "entangled" if d["F_lower"] > 0.5 else "not certified"
            print(f"  {d['F_lower']:.4f} ± {d['F_lower_err']:.4f} <= F <= {d['F_upper']:.4f} ± {d['F_upper_err']:.4f}"
                  f"   [{r['F_lower']:.4f} <= F <= {r['F_upper']:.4f}]   lower bound - 1/2 = "
                  f"{d['entangled_sigma']:+.1f} sigma ({verdict})")


def plot(out, results_dir):
    from plot_utils import plot_style

    plot_style()
    import matplotlib.pyplot as plt

    states = [s for s in ex.STATES if out["states"][s]["decoded"]]
    if not states:
        return []
    fig, axes = plt.subplots(1, len(states) + 1, figsize=(2.0 * (len(states) + 1), 2.3),
                             gridspec_kw=dict(width_ratios=[1] * len(states) + [1.2]))
    for ax, state in zip(axes, states):
        d = out["states"][state]["decoded"]
        names, vals, errs = [], [], []
        for basis in ("X", "Z"):
            for nm, (v, e) in d.get(f"stabilizers_{basis}", {}).items():
                if "*" in nm:
                    continue
                names.append(nm)
                vals.append(v)
                errs.append(e)
        x = np.arange(len(names))
        ax.bar(x, vals, 0.6, yerr=errs, color="#2e86c1", capsize=1.5, error_kw=dict(lw=0.6))
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=30)
        ax.set_ylim(-0.05, 1.0)
        ax.set_title(ex.STATE_LABELS[state], fontsize=6.5)
        ax.axhline(0, color="k", lw=0.4)
    axes[0].set_ylabel("logical stabilizer")
    ax = axes[-1]
    col = "#2e86c1"
    for i, state in enumerate(states):
        d = out["states"][state].get("decoded", {})
        if "F_lower" not in d:
            continue
        ax.vlines(i, d["F_lower"], d["F_upper"], color=col, lw=3, alpha=0.35, zorder=0)
        ax.errorbar(i, d["F_lower"], d["F_lower_err"], fmt="^", color=col, ms=3.5, capsize=1.5, lw=0.6,
                    label="lower bound" if i == 0 else None)
        ax.errorbar(i, d["F_upper"], d["F_upper_err"], fmt="v", color=col, ms=3.5, capsize=1.5, lw=0.6,
                    label="upper bound" if i == 0 else None)
    ax.axhline(0.5, color="k", ls="--", lw=0.6)
    ax.set_xticks(range(len(states)))
    ax.set_xticklabels([s.replace("_", " ") for s in states], rotation=30)
    ax.set_ylabel("fidelity bounds")
    ax.text(0.98, 0.98, "lower: p_X + p_Z − 1\nupper: min(p_X, p_Z)", transform=ax.transAxes, ha="right",
            va="top", fontsize=5.5)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=5.5, loc="lower left")
    fig.tight_layout(pad=0.4)
    path = os.path.join(results_dir, f"fig_states_{out['tag']}.pdf")
    fig.savefig(path)
    plt.close(fig)
    return [path]


def main():
    args = parse_args()
    out = analyze(pl.load_summary(args.results_dir, args.tag), args.tag)
    jpath = os.path.join(args.results_dir, f"states_analysis_{args.tag}.json")
    with open(jpath, "w") as f:
        json.dump(out, f, indent=1)
    print_table(out)
    print(f"\nsaved {jpath}")


if __name__ == "__main__":
    main()
