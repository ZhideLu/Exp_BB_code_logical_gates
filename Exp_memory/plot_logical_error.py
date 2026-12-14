"""Plot the logical error probability P_L(t) of the [[18,4,4]] BB-code memory
experiment in the style of Fig. 3a of K. Wang et al., Nature Physics,
"Demonstration of low-overhead quantum error correction codes":
filled green hexagons = experiment (with binomial error bars), open orange
hexagons = circuit-level Pauli simulation, solid / dashed lines = fits
(least squares on log[1 - P_L(t)], done in decode_experiment.py), dash-dotted
line = accumulated error of four independent physical qubits.

Input: Exp_results/logical_error_{tag}.json written by decode_experiment.py
(tag = exp_{basis}_{decoding} or sim{shots}_{basis}_{decoding}).

Usage:
    python plot_logical_error.py                                # Z basis, XYZ decoding
    python plot_logical_error.py --basis X --decoding XZ
    python plot_logical_error.py --T-us 51.53 --cycle-us 1.480  # add the physical-qubit line
    python plot_logical_error.py --sim-json Exp_results/logical_error_sim2000_Z_XYZ.json

From Python:
    from plot_logical_error import plot_from_results
    plot_from_results(results_dir="Exp_results", basis="Z", decoding="XYZ")
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.transforms import offset_copy

HERE = os.path.dirname(os.path.abspath(__file__))

# Colors taken from the published (vector) figure.
C_EXP = "#008000"   # experiment: green
C_SIM = "#d1800f"   # simulation: orange
C_PHYS = "#5f9ea0"  # physical qubits: teal (cadet blue)

# Sizes in pt for a 3.2 x 3.0 in panel. The published panel (~2.1 x 2.4 in) uses
# 5.5/6.5 pt fonts, 0.25 pt axes, 1.04/1.31 pt lines and 4.8 pt hexagons; scaled by ~1.23.
FS_TICK, FS_TEXT = 7.0, 8.0
LW_AXES = 0.4
LW_FIT, LW_PHYS = 1.3, 1.6
MS = 6.0                      # hexagon height
MEW_EXP, MEW_SIM = 0.6, 1.8   # marker edge widths (filled / open hexagons)
LW_ERR, CAPSIZE = 0.6, 1.5    # error bars

SERIES = {  # style per data source ("Pauli sim.": circuit-level Pauli simulation, not Pauli+)
    "exp": dict(color=C_EXP, mfc=C_EXP, mew=MEW_EXP, ls="-", label="Exp.", zorder=3.0),
    "sim": dict(color=C_SIM, mfc="none", mew=MEW_SIM, ls="--", label="Pauli sim.", zorder=3.2),
}
NUM_PHYSICAL = 4  # the physical-qubit reference line: four independent qubits


def _setup_style():
    """Arial (../Arial.ttf of the main folder) if available, editable PDF text."""
    ttf = os.path.join(HERE, "..", "Arial.ttf")
    if os.path.isfile(ttf):
        try:
            font_manager.fontManager.addfont(ttf)
        except Exception:  # unreadable font file: keep the default
            pass
    fonts = font_manager.fontManager.ttflist
    candidates = ("Arial", "Liberation Sans", "Helvetica")  # Liberation Sans: metric clone of Arial
    regular = [n for n in candidates if any(f.name == n for f in fonts)]
    italic = [n for n in candidates if any(f.name == n and f.style != "normal" for f in fonts)]
    rc = {"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",  # editable text
          "path.simplify": False}  # keep the fit curves smooth in the vector output
    if regular:
        rc["font.family"] = regular[0]
        if italic:  # math italics (P_L(t), t, Z) from the matching sans-serif italic
            rc.update({"mathtext.fontset": "custom", "mathtext.rm": regular[0],
                       "mathtext.it": italic[0] + ":italic", "mathtext.cal": regular[0]})
        else:
            rc["mathtext.fontset"] = "stixsans"
    plt.rcParams.update(rc)


_setup_style()


def load_results(path):
    with open(path) as f:
        return json.load(f)


def physical_error(m, T_us, cycle_us):
    """Error of one idle physical qubit after m cycles, [1 - exp(-m t_c / T)] / 2."""
    return (1 - np.exp(-cycle_us * np.asarray(m, float) / T_us)) / 2


def plot_panel(ax, exp, sim=None, physical=None, basis="Z"):
    """Draw the panel on `ax`.

    exp, sim : dicts loaded from logical_error_*.json (either may be None).
    physical : None or {"T_us": T, "cycle_us": t_c}; adds the accumulated error of
               four independent physical qubits, P_p(m) = 1 - (1 - eps_p(m))^4 with
               eps_p(m) = [1 - exp(-t_c m / T)] / 2 (T = T1 for Z, T2 for X basis).
    """
    t_max, handles = 7.0, []
    for key, d in (("exp", exp), ("sim", sim)):
        if d is None:
            continue
        st = SERIES[key]
        t = np.asarray(d["cycles"], float)
        p = np.asarray(d["P_L"], float)
        if key == "exp" and d.get("P_L_err") is not None:  # binomial standard error, behind the markers
            ax.errorbar(t, p, yerr=d["P_L_err"], fmt="none", ecolor=st["color"], elinewidth=LW_ERR,
                        capsize=CAPSIZE, capthick=LW_ERR, zorder=st["zorder"] - 0.1)
        ax.plot(t, p, ls="none", marker="h", ms=MS, color=st["color"], mfc=st["mfc"], mew=st["mew"],
                zorder=st["zorder"])
        t_max = max(t_max, t.max())
        label, fit = st["label"], d.get("fit") or {}
        if fit.get("P_L_fit") is not None:   # fitted curve saved by decode_experiment.py (from t = 1)
            tf = np.asarray(fit["cycle_interp"], float)
            ax.plot(tf, fit["P_L_fit"], ls=st["ls"], lw=LW_FIT, color=st["color"], zorder=2.0)
            t_max = max(t_max, tf.max())
        if fit.get("eps_L") is not None and np.isfinite(fit["eps_L"]):  # error per logical qubit per cycle
            label += f": {100 * fit['eps_L']:.2f}%"
        handles.append(Line2D([], [], ls="none", marker="h", ms=MS, color=st["color"], mfc=st["mfc"],
                              mec=st["color"], mew=st["mew"], label=label))

    if physical is not None:
        m = np.linspace(1, t_max, 200)
        eps_p = physical_error(m, physical["T_us"], physical["cycle_us"])
        ax.plot(m, 1 - (1 - eps_p) ** NUM_PHYSICAL, ls="-.", lw=LW_PHYS, color=C_PHYS, zorder=1.5)
        eps_1 = physical_error(1, physical["T_us"], physical["cycle_us"])
        handles.append(Line2D([], [], ls="-.", lw=LW_PHYS, color=C_PHYS, label=f"Physical: {100 * eps_1:.2f}%"))

    # axes: full box, outward ticks on left/bottom only, y = 0..1, integer cycles in x
    ax.set_xlim(0, t_max + 0.2)
    ax.set_ylim(0, 1)
    ax.set_xticks(np.arange(int(t_max) + 1))
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_yticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1.0"])
    ax.tick_params(direction="out", length=3.5, width=LW_AXES, pad=3.2, labelsize=FS_TICK,
                   top=False, right=False)
    for spine in ax.spines.values():
        spine.set_linewidth(LW_AXES)
    ax.set_xlabel(r"QEC cycle, $t$", fontsize=FS_TEXT, labelpad=4)
    ax.set_ylabel(r"Logical error probability, $P_{\mathrm{L}}(t)$", fontsize=FS_TEXT, labelpad=7)
    ax.text(0.64, 0.125, rf"Logical ${basis}$ basis", transform=ax.transAxes, ha="center", va="center",
            fontsize=FS_TEXT)
    if handles:  # frameless legend just inside the upper-left corner
        corner = offset_copy(ax.transAxes, fig=ax.figure, x=0.25 * FS_TEXT, y=-0.65 * FS_TEXT, units="points")
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, 1), bbox_transform=corner,
                  fontsize=FS_TEXT, frameon=False, numpoints=1, handlelength=2.15, handletextpad=0.5,
                  labelspacing=0.4, borderaxespad=0, borderpad=0)
    return ax


def find_sim_json(results_dir, basis, decoding):
    """results_dir/logical_error_sim{shots}_{basis}_{decoding}.json with the most shots, or None."""
    prefix, suffix = "logical_error_sim", f"_{basis}_{decoding}.json"
    best = None
    if os.path.isdir(results_dir):
        for name in os.listdir(results_dir):
            shots = name[len(prefix):-len(suffix)]
            if name.startswith(prefix) and name.endswith(suffix) and shots.isdigit():
                if best is None or int(shots) > best[0]:
                    best = (int(shots), os.path.join(results_dir, name))
    return best[1] if best else None


def plot_from_results(results_dir, basis="Z", decoding="XYZ", sim_json=None, physical=None, out_stem=None,
                      figsize=(3.2, 3.0), exp_json=None):
    """Load results_dir/logical_error_exp_{basis}_{decoding}.json (+ a simulation), draw the
    panel and save {out_stem}.pdf (default results_dir/fig_logical_error_{basis}_{decoding}).

    sim_json : simulation JSON path; None = the logical_error_sim{shots}_{basis}_{decoding}.json
               in results_dir with the most shots, if any; False = no simulation.
    physical : None or {"T_us": ..., "cycle_us": ...} (see plot_panel).
    exp_json : experiment JSON path (default results_dir/logical_error_exp_{basis}_{decoding}.json).
    Returns the written paths ([] if neither experiment nor simulation results exist).
    """
    if exp_json is None:
        exp_json = os.path.join(results_dir, f"logical_error_exp_{basis}_{decoding}.json")
    exp = load_results(exp_json) if os.path.isfile(exp_json) else None
    if sim_json is None:
        sim_json = find_sim_json(results_dir, basis, decoding)
    sim = load_results(sim_json) if sim_json else None
    if exp is None and sim is None:
        print(f"(plot skipped: {exp_json} not found)")
        return []
    if exp is None:
        print(f"(note: {exp_json} not found; plotting the simulation only)")

    w, h = figsize
    fig = plt.figure(figsize=figsize)
    ax = fig.add_axes((0.54 / w, 0.44 / h, 1 - 0.62 / w, 1 - 0.54 / h))  # fixed margins in inches
    plot_panel(ax, exp, sim, physical, basis)

    if out_stem is None:
        out_stem = os.path.join(results_dir, f"fig_logical_error_{basis}_{decoding}")
    os.makedirs(os.path.dirname(os.path.abspath(out_stem)), exist_ok=True)
    paths = [out_stem + ".pdf"]
    fig.savefig(paths[0])
    plt.close(fig)
    print("saved " + ", ".join(paths) + (f"  (simulation: {os.path.basename(sim_json)})" if sim else ""))
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default=os.path.join(HERE, "Exp_results"))
    ap.add_argument("--basis", default="Z", choices=["Z", "X"])
    ap.add_argument("--decoding", default="XYZ", choices=["XYZ", "XZ"])
    ap.add_argument("--sim-json", default=None,
                    help="simulation JSON (default: logical_error_sim*_{basis}_{decoding}.json with most shots)")
    ap.add_argument("--no-sim", action="store_true", help="do not overlay a simulation")
    ap.add_argument("--exp-json", default=None,
                    help="experiment JSON (default: results-dir/logical_error_exp_{basis}_{decoding}.json)")
    ap.add_argument("--T-us", type=float, help="T1 (Z basis) or T2 (X basis) in us, for the physical line")
    ap.add_argument("--cycle-us", type=float, help="QEC cycle duration in us, for the physical line")
    ap.add_argument("--out-stem", default=None, help="output path without extension")
    args = ap.parse_args()
    if (args.T_us is None) != (args.cycle_us is None):
        ap.error("--T-us and --cycle-us must be given together")
    physical = None if args.T_us is None else {"T_us": args.T_us, "cycle_us": args.cycle_us}
    paths = plot_from_results(args.results_dir, args.basis, args.decoding,
                              sim_json=False if args.no_sim else args.sim_json,
                              physical=physical, out_stem=args.out_stem, exp_json=args.exp_json)
    if not paths:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
