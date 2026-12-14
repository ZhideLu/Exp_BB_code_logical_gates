"""Parity-resolved analysis of the transversal-gate RB (Methods: Benchmarking of transversal logical gates), from the decoded results of
decode_experiment.py (decoding_results/summary_{tag}.json):

  RB          <Zbar_S>(m), averaged over the random sequences, fitted with A_S f_S^m
  M-memory    <Zbar_S>(N) -> per-round Pauli fidelity c_S of the mixed orbit member Mbar^(S)
  Z memory    <Zbar_S>(N) -> a_S
  X memory    <Xbar_S'>(N), Xbar_S' = Trans(H) Zbar_S Trans(H)^dag (ED Tab. 2) -> b_S
  fbar_S = (a_S + b_S + c_S) / 3,  g_S = f_S / fbar_S,
  F_gate = (1/15) sum_S g_S,  r_gate = 1 - F_gate  (average over the 45 accessible logical Paulis)
  per logical qubit: 1 - F_gate^(1/4)  (error per gate per logical qubit; the 4th root, as for eps_L)

S runs over the 15 nonempty subsets of the four logical qubits. The memory references are the Z and
X memory measured with the gate experiments (Exp_data/c: memory_Z_*, memory_X_*), decoded here like
the RB, with X6 and Z6 left out.
Errors: f_S, a_S, b_S, c_S are weighted fits (error bars of the points: standard error over the RB
sequences, binomial errors of the references), and the fit errors are propagated to g_S. The error
of F_gate is a bootstrap over the RB sequences (resampled per m) and over the shots of every
reference dataset (resampled from the counts of the 16 logical-error patterns, so the 15 parities of
one dataset stay correlated); with --bootstrap 0 it is the error of the mean of g_S as if the 15 g_S
were independent ("naive"), which underestimates it. The error of 1 - F_gate^(1/4) is propagated from
that of F_gate.

Usage:
    python analyze_rb.py                         # tag exp
    python analyze_rb.py --tag sim1000
    python analyze_rb.py --fit-m 1-5 --fit-mmem 1-5 --fit-memory 2-6

Outputs: decoding_results/rb_analysis_{tag}.json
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

S_NAMES = [lg.subset_name(S) for S in lg.SUBSETS]                     # Z1, Z2, ..., Z1Z2Z3Z4
X_IMAGE = {lg.subset_name(S): lg.subset_name(lg.h_image_subset(S), "X") for S in lg.SUBSETS}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="exp", help="exp, sim{shots}, ... (decoding_results/summary_{tag}.json)")
    ap.add_argument("--results-dir", default=os.path.join(HERE, "decoding_results"))
    ap.add_argument("--fit-m", default="1-5", help="RB lengths used in the fit (default: m >= 1)")
    ap.add_argument("--fit-mmem", default="1-5", help="M-memory N used in the fit (default: N >= 1)")
    ap.add_argument("--fit-memory", default="2-6", help="memory N used in the fit (default: N >= 2, as Exp_memory)")
    ap.add_argument("--bootstrap", type=int, default=500,
                    help="bootstrap resamples for the error of F_gate (0 = naive error, see the docstring)")
    ap.add_argument("--seed", type=int, default=1)
    return ap.parse_args()


# Data
def rb_points(summary):
    """{m: (per-sequence array n_seq x 15, binomial errors n_seq x 15)} of <Zbar_S>."""
    by_m = {}
    for s in summary.values():
        if s.get("kind") != "rb":
            continue
        by_m.setdefault(s["m"], []).append(([s["parities"][k][0] for k in S_NAMES],
                                            [s["parities"][k][1] for k in S_NAMES]))
    return {m: (np.array([v for v, _ in rows]), np.array([e for _, e in rows])) for m, rows in sorted(by_m.items())}


def mean_err(vals, errs):
    """Mean over sequences; error = standard error over sequences, but not below the binomial error
    of the mean (binomial error if there is only one sequence)."""
    if vals.shape[0] >= 2:
        k = vals.shape[0]
        sem = vals.std(axis=0, ddof=1) / np.sqrt(k)
        return vals.mean(axis=0), np.maximum(sem, np.sqrt((errs ** 2).sum(axis=0)) / k)
    return vals[0], errs[0]


def series(summary, kind, basis=None, names=S_NAMES):
    """({N: (15 parities, errors)}, {N: 16 error-pattern counts})."""
    pts, counts = {}, {}
    for s in summary.values():
        if s.get("kind") != kind or (basis and s.get("basis") != basis):
            continue
        pts[s["N"]] = (np.array([s["parities"][k][0] for k in names]), np.array([s["parities"][k][1] for k in names]))
        counts[s["N"]] = np.array(s["error_pattern_counts"])
    return dict(sorted(pts.items())), counts


def reference_series(summary, basis):
    """(points, error-pattern counts) of the memory reference of `basis` (memory_{basis}_*); for the
    X basis the parities are those of the X members Xbar^(S), in the order of S_NAMES."""
    names = S_NAMES if basis == "Z" else [X_IMAGE[k] for k in S_NAMES]
    return series(summary, "memory", basis=basis, names=names)


# Fits
def fit_series(pts, use, j, label=None):
    """Fit A f^t to parity j of the series pts over t in `use`; None (with a warning if `label` is
    given) if there are fewer than two points or the fit fails."""
    t = [x for x in use if x in pts]
    if len(t) < 2:
        return None
    y = np.array([pts[x][0][j] for x in t])
    e = np.array([pts[x][1][j] for x in t])
    try:
        A_, f, sA, sf = lg.fit_exponential(t, y, e)
    except Exception as exc:   # e.g. a parity that has decayed to zero
        if label:
            print(f"warning: fit of {label} failed ({exc})", flush=True)
        return None
    return dict(A=A_, f=f, A_err=sA, f_err=sf, t=t)


def analyze(summary, args):
    use_m, use_mmem, use_mem = (pl.parse_ints(x) for x in (args.fit_m, args.fit_mmem, args.fit_memory))
    rb = rb_points(summary)
    rb_mean = {m: mean_err(v, e) for m, (v, e) in rb.items()}
    mmem, mmem_counts = series(summary, "m_memory")
    memZ, memZ_counts = reference_series(summary, "Z")
    memX, memX_counts = reference_series(summary, "X")
    missing = [n for n, d in (("RB", rb_mean), ("M-memory", mmem), ("Z memory", memZ), ("X memory", memX)) if not d]
    if missing:
        print(f"warning: no data for {missing}; F_gate needs all four", flush=True)
    # reference series for the bootstrap: (points, error-pattern counts, parity subsets, fit range)
    refs = dict(a=(memZ, memZ_counts, lg.SUBSETS, use_mem),
                b=(memX, memX_counts, [lg.h_image_subset(S) for S in lg.SUBSETS], use_mem),
                c=(mmem, mmem_counts, lg.SUBSETS, use_mmem))

    rows = []
    for j, S in enumerate(S_NAMES):
        fr = fit_series(rb_mean, use_m, j, f"RB {S}")
        fa = fit_series(memZ, use_mem, j, f"Z memory {S}")
        fb = fit_series(memX, use_mem, j, f"X memory {X_IMAGE[S]}")
        fc = fit_series(mmem, use_mmem, j, f"M-memory {S}")
        row = dict(S=S, X_member=X_IMAGE[S], rb=fr, a=fa, b=fb, c=fc)
        if fr and fa and fb and fc:
            fbar = (fa["f"] + fb["f"] + fc["f"]) / 3
            fbar_err = np.sqrt(fa["f_err"] ** 2 + fb["f_err"] ** 2 + fc["f_err"] ** 2) / 3
            g = fr["f"] / fbar
            g_err = np.sqrt((fr["f_err"] / fbar) ** 2 + (fr["f"] * fbar_err / fbar ** 2) ** 2)
            row.update(fbar=fbar, fbar_err=float(fbar_err), g=g, g_err=float(g_err))
        rows.append(row)

    out = dict(tag=args.tag, fit_m=use_m, fit_mmem=use_mmem, fit_memory=use_mem,
               parities=rows,
               rb_points={str(m): [v.tolist(), e.tolist()] for m, (v, e) in rb_mean.items()},
               mmem_points={str(N): [v.tolist(), e.tolist()] for N, (v, e) in mmem.items()},
               memZ_points={str(N): [v.tolist(), e.tolist()] for N, (v, e) in memZ.items()},
               memX_points={str(N): [v.tolist(), e.tolist()] for N, (v, e) in memX.items()},
               sequences_per_m={str(m): int(v.shape[0]) for m, (v, _) in rb.items()})
    g = [r["g"] for r in rows if "g" in r]
    if len(g) == len(S_NAMES):
        F = float(np.mean(g))
        out.update(F_gate=F, r_gate=1 - F, F_gate_err_naive=float(np.sqrt(sum(r["g_err"] ** 2 for r in rows)) / 15),
                   avg_gate_infidelity_estimate=15 / 16 * (1 - F))
        if args.bootstrap:
            out["F_gate_err"] = bootstrap(rb, rows, use_m, refs, args)
        # per logical qubit (as eps_L): 1 - F_gate^(1/4), error propagated from that of F_gate
        out.update(r_gate_per_qubit=1 - F ** 0.25, r_gate_per_qubit_err=f_gate_err(out)[0] / 4 * F ** -0.75)
    elif not missing:
        print(f"warning: F_gate not computed, no fit for {[r['S'] for r in rows if 'g' not in r]}", flush=True)
    return out


def bootstrap(rb, rows, use_m, refs, args):
    """Error of F_gate: half the central 68% interval of F_gate over bootstrap resamples (the
    percentile interval, unlike the standard deviation, is insensitive to rare resamples in which a
    fit degenerates). Every resample draws the RB sequences of each m with replacement and the
    shots of each reference dataset (memory, M-memory) from the multinomial distribution of its 16
    logical-error patterns, and refits everything; the 15 parities of one reference dataset thus
    stay correlated."""
    rng = np.random.default_rng(args.seed)
    Fs = []
    for _ in range(args.bootstrap):
        rb_s = {}
        for m, (v, e) in rb.items():
            pick = rng.integers(0, v.shape[0], v.shape[0])
            vv = v[pick]
            if v.shape[0] == 1:   # single dataset (m = 0): parametric resample
                vv = v + rng.normal(0, 1, v.shape) * e
            rb_s[m] = mean_err(vv, e[pick])
        ref_fits = {}
        for k, (pts, counts, subsets, use) in refs.items():
            pts_b = {}
            for N, cnt in counts.items():
                draw = rng.multinomial(int(cnt.sum()), cnt / cnt.sum())
                pts_b[N] = (lg.parities_from_counts(draw, subsets), pts[N][1])   # same fit weights
            ref_fits[k] = [fit_series(pts_b, use, j) for j in range(len(rows))]
        gs = []
        for j in range(len(rows)):
            fr = fit_series(rb_s, use_m, j)
            if fr is None:
                continue
            fs = [(ref_fits[k][j] or {}).get("f", np.nan) for k in "abc"]
            gs.append(fr["f"] / np.mean(fs))
        if len(gs) == len(rows) and np.all(np.isfinite(gs)):
            Fs.append(np.mean(gs))
    if len(Fs) < 2:
        return float("nan")
    lo, hi = np.percentile(Fs, [15.87, 84.13])
    return float((hi - lo) / 2)


# Output
def f_gate_err(out):
    """(error of F_gate, label): bootstrap, or the naive error with --bootstrap 0."""
    if "F_gate_err" in out:
        return out["F_gate_err"], ""
    return out["F_gate_err_naive"], " (naive)"


def print_table(out):
    print(f"[{out['tag']}] fits over m={out['fit_m']}, M-memory N={out['fit_mmem']}, memory N={out['fit_memory']}")
    print(f"{'S':>9} {'X member':>9} {'f_S (RB)':>16} {'a_S (Z mem)':>16} {'b_S (X mem)':>16} {'c_S (M-mem)':>16} "
          f"{'g_S = f/fbar':>16}")
    fmt = lambda d: f"{d['f']:.4f}±{d['f_err']:.4f}" if d else "-"
    for r in out["parities"]:
        g = f"{r['g']:.4f}±{r['g_err']:.4f}" if "g" in r else "-"
        print(f"{r['S']:>9} {r['X_member']:>9} {fmt(r['rb']):>16} {fmt(r['a']):>16} {fmt(r['b']):>16} "
              f"{fmt(r['c']):>16} {g:>16}")
    if "F_gate" in out:
        err, label = f_gate_err(out)
        print(f"\nF_gate = {out['F_gate']:.4f} ± {err:.4f}{label}   r_gate = {out['r_gate']:.4f}   "
              f"(average gate infidelity for near-depolarizing noise ~ 15/16 r_gate = "
              f"{out['avg_gate_infidelity_estimate']:.4f})")
        print(f"per logical qubit: 1 - F_gate^(1/4) = {out['r_gate_per_qubit']:.4f} ± "
              f"{out['r_gate_per_qubit_err']:.4f}{label}")


def plot(out, results_dir):
    from plot_utils import plot_style

    plot_style()
    import matplotlib.pyplot as plt

    tag = out["tag"]
    paths = []
    # decays
    fig, axes = plt.subplots(3, 5, figsize=(7.2, 4.4), sharex=True, sharey=True)
    series_ = [("rb_points", "RB (m)", "k", "o"), ("mmem_points", "M-memory (N)", "#c0392b", "s"),
               ("memZ_points", "Z memory (N)", "#2e86c1", "^"), ("memX_points", "X memory (N)", "#28b463", "v")]
    for j, ax in enumerate(axes.ravel()):
        r = out["parities"][j]
        for key, label, col, mk in series_:
            pts = out[key]
            if not pts:
                continue
            t = sorted(int(x) for x in pts)
            y = [pts[str(x)][0][j] for x in t]
            e = [pts[str(x)][1][j] for x in t]
            ax.errorbar(t, y, e, fmt=mk, ms=2.5, color=col, mfc="white" if key != "rb_points" else col,
                        mew=0.6, lw=0.6, capsize=1, label=label)
            fitkey = {"rb_points": "rb", "mmem_points": "c", "memZ_points": "a", "memX_points": "b"}[key]
            if r.get(fitkey):
                tt = np.linspace(0, 6, 50)
                ax.plot(tt, r[fitkey]["A"] * r[fitkey]["f"] ** tt, color=col, lw=0.6)
        ax.set_title(f"{r['S']}" + (f"  g={r['g']:.3f}" if "g" in r else ""), fontsize=6.5, pad=2)
        ax.set_ylim(0, 1.05)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=6, frameon=False)
    for ax in axes[-1]:
        ax.set_xlabel("m or N")
    for ax in axes[:, 0]:
        ax.set_ylabel("parity expectation")
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, 0.95))
    paths.append(os.path.join(results_dir, f"fig_rb_decays_{tag}.pdf"))
    fig.savefig(paths[-1])
    plt.close(fig)
    # g_S
    rows = [r for r in out["parities"] if "g" in r]
    if rows:
        fig, ax = plt.subplots(figsize=(3.6, 2.2))
        x = np.arange(len(rows))
        ax.errorbar(x, [r["g"] for r in rows], [r["g_err"] for r in rows], fmt="o", ms=3, color="k", lw=0.7,
                    capsize=1.5)
        if "F_gate" in out:
            err, label = f_gate_err(out)
            ax.axhline(out["F_gate"], color="#c0392b", lw=0.8)
            ax.axhspan(out["F_gate"] - err, out["F_gate"] + err, color="#c0392b", alpha=0.15, lw=0)
            ax.set_title(f"F_gate = {out['F_gate']:.4f} ± {err:.4f}{label}", color="#c0392b", fontsize=7, pad=3)
        ax.set_xticks(x)
        ax.set_xticklabels([r["S"] for r in rows], rotation=60, ha="right", fontsize=5.5)
        ax.set_ylabel("f_S / fbar_S")
        fig.tight_layout(pad=0.4)
        paths.append(os.path.join(results_dir, f"fig_rb_gate_{tag}.pdf"))
        fig.savefig(paths[-1])
        plt.close(fig)
    return paths


def main():
    args = parse_args()
    out = analyze(pl.load_summary(args.results_dir, args.tag), args)
    path = os.path.join(args.results_dir, f"rb_analysis_{args.tag}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print_table(out)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
