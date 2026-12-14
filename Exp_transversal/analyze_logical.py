"""Block failure versus the number of QEC rounds of the decoded memory, M-memory and RB data
(decoding_results/summary_{tag}.json of decode_experiment.py), all in one panel, with the fits
1 - P_L = B (1 - eps_L)^(4 t) (LG_BB_codes.fit_logical_error). P_L = probability that at least one of
the four logical qubits is wrong; eps_L = logical error per logical qubit per cycle.

  Z, X memory  t = N = number of rounds; fit over --fit-memory (default N >= 2)
  M-memory     t = N = rounds between HSH and (HSH)^-1 (N + 1 rounds in total); fit over --fit-mmem
               (default N >= 1)
  RB           t = m = number of random gates, each followed by one round (m + 1 rounds in total);
               every point is the mean of P_L over the sequences of that m (error: standard error over
               the sequences, at least the binomial error of the mean); fit over --fit-m (default m >= 1)

The fitted eps_L of every series is given in the legend of the figure.

Usage:
    python analyze_logical.py                      # tag exp
    python analyze_logical.py --tag exp_first200
Outputs: decoding_results/logical_{tag}.json
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import exp_pipeline as pl
import LG_BB_codes as lg

SERIES = [("memory", "Z", "Z memory"), ("memory", "X", "X memory"), ("m_memory", "Z", "M-memory"), ("rb", "Z", "RB")]
STYLE = {("memory", "Z"): ("#c8372d", "s"), ("memory", "X"): ("#1f6fb4", "s"), ("m_memory", "Z"): ("#7d3c98", "^"),
         ("rb", "Z"): ("k", "o")}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="exp", help="exp, sim{shots}, ... (decoding_results/summary_{tag}.json)")
    ap.add_argument("--results-dir", default=os.path.join(HERE, "decoding_results"))
    ap.add_argument("--fit-memory", default="2-6", help="memory N used in the fit (default N >= 2)")
    ap.add_argument("--fit-mmem", default="1-5", help="M-memory N used in the fit (default N >= 1)")
    ap.add_argument("--fit-m", default="1-5", help="RB lengths m used in the fit (default m >= 1)")
    return ap.parse_args()


def fit(t, PL):
    """Fit 1 - P_L = B A^t (LG_BB_codes.fit_logical_error): eps_L per logical qubit per cycle, its
    error (NaN from two points), A = (1 - eps_L)^4 and B."""
    if len(t) < 2 or max(PL) >= 1:
        return None
    eps, err, (P0,) = lg.fit_logical_error(PL, t, [0])     # P0 = fitted P_L at t = 0 = 1 - B
    return dict(eps_L=float(eps), eps_L_err=float(err), A=float((1 - eps) ** lg.NUM_LOGICAL), B=float(1 - P0),
                t=[int(x) for x in t])


def rb_rows(summary):
    """One point per m: mean P_L over the RB sequences of length m."""
    by_m = {}
    for s in summary.values():
        if s.get("kind") == "rb":
            by_m.setdefault(s["m"], []).append(s)
    rows = []
    for m, ss in sorted(by_m.items()):
        p = np.array([s["P_fail"] for s in ss])
        e = np.array([s["P_fail_err"] for s in ss])
        k = len(ss)
        err = max(p.std(ddof=1) / np.sqrt(k), np.sqrt((e ** 2).sum()) / k) if k > 1 else float(e[0])
        rows.append(dict(N=m, rounds=int(ss[0].get("rounds", m + 1)), sequences=k, shots=int(sum(s["shots"] for s in ss)),
                         P_L=float(p.mean()), P_L_err=float(err)))
    return rows


def analyze(summary, args):
    fits = dict(memory=pl.parse_ints(args.fit_memory), m_memory=pl.parse_ints(args.fit_mmem),
                rb=pl.parse_ints(args.fit_m))
    out = {"tag": args.tag, "fit_memory": fits["memory"], "fit_mmem": fits["m_memory"], "fit_m": fits["rb"],
           "series": []}
    for kind, basis, label in SERIES:
        if kind == "rb":
            rows = rb_rows(summary)
            if rows:
                ks = sorted({r["sequences"] for r in rows})
                label += (", mean over the sequences" if len(ks) > 1 else
                          ", 1 sequence" if ks[0] == 1 else f", mean of {ks[0]} sequences")
        else:
            pts = sorted(((s["N"], s) for s in summary.values() if s.get("kind") == kind and
                          (s.get("basis") or "Z") == basis), key=lambda x: x[0])
            rows = [dict(N=n, rounds=s.get("rounds", n + 1 if kind == "m_memory" else n), shots=s["shots"],
                         P_L=s["P_fail"], P_L_err=s["P_fail_err"]) for n, s in pts]
        if not rows:
            continue
        sel = [r for r in rows if r["N"] in fits[kind]]
        out["series"].append(dict(kind=kind, basis=basis, label=label, t="m" if kind == "rb" else "N", points=rows,
                                  fit=fit([r["N"] for r in sel], [r["P_L"] for r in sel]) if sel else None))
    return out


def print_table(out):
    print(f"[{out['tag']}] block failure P_L (any of the 4 logical qubits) and eps_L = logical error per logical "
          f"qubit per cycle (fit 1 - P_L = B (1 - eps_L)^(4t))")
    for s in out["series"]:
        f, t = s["fit"], s["t"]
        ftxt = (f"eps_L = {100 * f['eps_L']:.2f} ± {100 * f['eps_L_err']:.2f} % ({t} = {f['t']})" if f else "no fit")
        print(f"\n{s['label']}: {ftxt}")
        print(f"  {t:>2} {'rounds':>6} {'shots':>7} {'P_L':>16}")
        for r in s["points"]:
            print(f"  {r['N']:>2} {r['rounds']:>6} {r['shots']:>7} {r['P_L']:>9.4f} ± {r['P_L_err']:.4f}")


def _span(values):
    """2,3,4,5,6 -> "2–6"; non-contiguous values are listed."""
    v = sorted(values)
    if len(v) > 2 and v == list(range(v[0], v[-1] + 1)):
        return f"{v[0]}–{v[-1]}"
    return ", ".join(map(str, v))


def eps_label(label, f):
    """Legend label with the fitted eps_L (per logical qubit per cycle)."""
    if not f or not np.isfinite(f["eps_L"]):
        return label
    err = f" ± {100 * f['eps_L_err']:.2f}" if np.isfinite(f["eps_L_err"]) else ""
    return label + rf": $\varepsilon_L$ = {100 * f['eps_L']:.2f}{err}%"


def plot(out, results_dir):
    from plot_utils import plot_style

    plot_style()
    import matplotlib.pyplot as plt

    rounds = [r["rounds"] for s in out["series"] for r in s["points"]]
    r_min, r_max = min(rounds), max(rounds)
    fig, ax = plt.subplots(figsize=(3.6, 3.1))
    for s in out["series"]:
        col, mk = STYLE[s["kind"], s["basis"]]
        off = 0 if s["kind"] == "memory" else 1        # rounds = t, or t + 1 (M-memory: N + 1, RB: m + 1)
        f = s["fit"]
        ax.errorbar([r["rounds"] for r in s["points"]], [r["P_L"] for r in s["points"]],
                    [r["P_L_err"] for r in s["points"]], fmt=mk, ms=3.4, color=col, mew=0.6, lw=0.6, capsize=1.2,
                    label=eps_label(s["label"], f), zorder=3)
        if f:
            t = np.linspace(min(f["t"]), max(max(f["t"]), r_max - off), 60)
            ax.plot(t + off, 1 - f["B"] * f["A"] ** t, color=col, lw=0.7, zorder=2)
    ax.set_xlabel("number of QEC rounds")
    ax.set_ylabel("block failure $P_L$")
    ax.set_ylim(0, 1)
    ax.set_xlim(r_min - 0.5, r_max + 0.5)
    ax.set_xticks(range(r_min, r_max + 1))
    ax.grid(lw=0.3, color="0.9")
    ax.legend(fontsize=5.4, frameon=False, loc="lower right", handletextpad=0.4)
    fig.text(0.5, 0.012,
             r"$\varepsilon_L$: logical error per logical qubit per cycle, fit $1 - P_L = B\,(1 - \varepsilon_L)^{4t}$"
             "\n" rf"t = N = {_span(out['fit_memory'])} rounds (memory), N = {_span(out['fit_mmem'])} rounds between "
             rf"the gates (M-memory), m = {_span(out['fit_m'])} gates (RB)",
             ha="center", va="bottom", fontsize=5.0, color="0.3", linespacing=1.4)
    fig.tight_layout(pad=0.4, rect=(0, 0.085, 1, 1))
    path = os.path.join(results_dir, f"fig_logical_{out['tag']}.pdf")
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    args = parse_args()
    out = analyze(pl.load_summary(args.results_dir, args.tag), args)
    if not out["series"]:
        raise SystemExit(f"no memory, M-memory or RB datasets in summary_{args.tag}.json")
    res = os.path.join(args.results_dir, f"logical_{args.tag}.json")
    with open(res, "w") as f:
        json.dump(out, f, indent=1)
    print_table(out)
    print(f"\nsaved {res}")


if __name__ == "__main__":
    main()
