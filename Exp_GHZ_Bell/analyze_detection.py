"""Detection probabilities of the logical GHZ and Bell state experiments, compared with the noise
model of the decoder. No decoding is needed.

For every dataset the raw readouts are converted into detection events with its circuit
(experiments.py), and the probability of every detector is computed:
  round 1        the checks and products of checks whose value the initial state fixes
  final readout  the checks of the readout basis from the data qubits vs round 1 through Trans(H)
The noise model (dashes in the figure, "model" in the JSON) gives the exact detection probabilities
of the detector error model of the decoder.

Usage:
    python analyze_detection.py                  # every dataset with raw data
    python analyze_detection.py --no-model       # without the noise model

Outputs (detection_results/): detection_{tag}.json, fig_detection_{tag}.pdf
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import detection_utils as du
import experiments as ex
from plot_utils import plot_style


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=ex.RAW_DIR)
    ap.add_argument("--results-dir", default=os.path.join(HERE, "detection_results"),
                    help="output folder (default: detection_results/)")
    ap.add_argument("--tag", default="exp")
    ap.add_argument("--no-model", action="store_true", help="no comparison with the noise model")
    ap.add_argument("--no-plot", action="store_true")
    return ap.parse_args()


def plot(out, path):
    """Every detector of every dataset (round 1, then final readout); dashes: noise model."""
    import matplotlib.pyplot as plt

    sts = list(out["datasets"].values())
    ncol = 2
    nrow = (len(sts) + 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.0, 1.9 * nrow + 0.2), squeeze=False)
    for ax, st in zip(axes.flat, sts):
        r1 = [r for r in st["detectors"] if r["layer"] == 1]
        r2 = [r for r in st["detectors"] if r["layer"] == 2]
        rows = r1 + r2
        model = [r["model"] for r in rows]
        du.bar_panel(ax, [("data", "#2e86c1", [r["p"] for r in rows], [r["err"] for r in rows],
                           None if any(m is None for m in model) else model)],
                     [r["check"] for r in rows], f"{ex.STATE_LABELS[st['state']]}, {st['readout_basis']} readout",
                     legend=False)
        ax.axvline(len(r1) - 0.5, color="k", lw=0.5, ls=":")
        ax.text(len(r1) / 2 - 0.5, 0.52, "round 1", ha="center", fontsize=5.5)
        ax.text(len(r1) + len(r2) / 2 - 0.5, 0.52, "final readout", ha="center", fontsize=5.5)
        ax.set_ylim(0, 0.56)
    for ax in axes[:, 0]:
        ax.set_ylabel("detection probability")
    for ax in list(axes.flat)[len(sts):]:
        ax.set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=6)
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, 0.96))
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    args = parse_args()
    names = ex.available(ex.all_names(), args.raw_dir)
    if not names:
        raise SystemExit(f"no raw data in {args.raw_dir}")
    out = {"datasets": {}}
    for name in names:
        st = du.dataset_stats(name, ex.circuit(name), ex.raw_files(name, args.raw_dir), not args.no_model)
        st.update(ex.parse(name))
        out["datasets"][name] = st
    os.makedirs(args.results_dir, exist_ok=True)
    path = os.path.join(args.results_dir, f"detection_{args.tag}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("mean detection probability per layer:")
    for st in out["datasets"].values():
        print("  " + du.format_layers(st))
    print(f"saved {path}")
    if not args.no_plot:
        plot_style()
        print(f"saved {plot(out, os.path.join(args.results_dir, f'fig_detection_{args.tag}.pdf'))}")


if __name__ == "__main__":
    main()
