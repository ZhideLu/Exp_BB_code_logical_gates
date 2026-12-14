"""Shared code of the benchmark of Auto(x), Auto(x^2), fold-H and of its reference (Exp_reference,
Exp_automorphism, Exp_fold): datasets, raw files, decoding run, per-input summary, reference-normalized
fidelities F_mu(s) = p_mu(s) / p_{ref,mu}(s), 32-input gate fidelity F_g (`F_gate`), per-logical-qubit
error eps_g = 1 - F_g^(1/4) (`Delta_per_qubit`), and optional diagnostic figures.

Datasets {gate}_{basis}: gate = ref (no gate), auto_x, auto_x2 or fold_H; basis = Z or X, the basis
of the input. The input is the product state of the logical basis state b = (b1, b2, b3, b4)
(LG_BB_codes.logical_input_flips) -> 1 QEC round -> readout of the check qubits -> gate (none for
ref) -> readout of all data qubits, in the input basis (ref, Auto(x), Auto(x^2)) or in the other
basis (Fold(H)).

Raw data (in Exp_data/): one file per input, {prefix}_b{b1b2b3b4}_prep{Z|X}[_ro{Z|X}].mat with
prefix ref, autox, autox2 or foldh (_ro only for Fold(H)); or the whole dataset in {name}.mat or
{name}_*.mat. The initial_state of a per-input file must be the input of its name.
"""

import json
import os
import re

import numpy as np

import LG_BB_codes as lg
import exp_pipeline as pl

GATES = lg.GATES                    # ("ref", "auto_x", "auto_x2", "fold_H")
BASES = ("Z", "X")
GATE_LABELS = {"ref": "Reference", "auto_x": "Auto(x)", "auto_x2": "Auto(x²)", "fold_H": "fold-H"}
FILE_PREFIX = {"ref": "ref", "auto_x": "autox", "auto_x2": "autox2", "fold_H": "foldh"}
INPUT_LABELS = [format(k, "04b") for k in range(16)]       # "b1b2b3b4": 0000, 0001, ..., 1111
# INPUT_STATES[basis][label]: initial_state row of the input (L0..L8, R0..R8; 1 = |1> or |->)
INPUT_STATES = {basis: {lab: lg.BENCHMARK_INPUTS[basis][k] for k, lab in enumerate(INPUT_LABELS)} for basis in BASES}
COLORS = {"Z": "#2e86c1", "X": "#28b463"}


class InputLabelError(Exception):
    """A per-input raw data file whose initial_state is not the input of its file name."""


# Datasets and raw files
def names(gates=GATES, bases=BASES):
    return [f"{g}_{b}" for g in gates for b in bases]


def parse(name):
    mt = re.fullmatch(r"(ref|auto_x|auto_x2|fold_H)_([ZX])", name)
    if not mt:
        raise ValueError(f"unknown dataset name {name}")
    gate, basis = mt.groups()
    return dict(gate=gate, input_basis=basis, readout_basis=lg.gate_readout_basis(gate, basis))


def circuit(name, noise=lg.NoiseParams()):
    p = parse(name)
    return lg.gate_benchmark_circuit(p["gate"], p["input_basis"], noise)


def input_label(bits):
    return "".join(str(int(b)) for b in bits)


def file_name(gate, basis, label):
    """Per-input raw data file, e.g. foldh_b0110_prepZ_roX.mat."""
    ro = lg.gate_readout_basis(gate, basis)
    return f"{FILE_PREFIX[gate]}_b{label}_prep{basis}" + (f"_ro{ro}" if ro != basis else "") + ".mat"


def input_files(name, raw_dir):
    """{input label: path} of the per-input files of a dataset in raw_dir."""
    p = parse(name)
    paths = {lab: os.path.join(raw_dir, file_name(p["gate"], p["input_basis"], lab)) for lab in INPUT_LABELS}
    return {lab: f for lab, f in paths.items() if os.path.isfile(f)}


_CHECKED = {}


def _input_problem(path, basis, label):
    """None if the file holds only the input `label`, otherwise the problem."""
    from scipy.io import loadmat

    d = loadmat(path, variable_names=["initial_state"])
    if "initial_state" not in d:
        return f"{os.path.basename(path)}: no initial_state"
    ini = np.asarray(d["initial_state"])
    if ini.ndim != 2 or ini.shape[1] != lg.N_DATA:
        return f"{os.path.basename(path)}: initial_state has shape {ini.shape}"
    rows = np.unique(ini, axis=0)
    if len(rows) == 1 and np.array_equal(rows[0], INPUT_STATES[basis][label]):
        return None
    found = sorted({lab for r in rows for lab, v in INPUT_STATES[basis].items() if np.array_equal(r, v)})
    return (f"{os.path.basename(path)}: initial_state has {len(rows)} distinct rows"
            + (f" (inputs {', '.join(found)})" if found else " (not inputs of this basis)"))


def check_input_files(name, files):
    """Label check: every per-input file ({label: path}) holds only its own input. Raises
    InputLabelError; the result of a file is kept until it changes."""
    basis = parse(name)["input_basis"]
    bad = []
    for lab, f in sorted(files.items()):
        st = os.stat(f)
        key = (os.path.abspath(f), st.st_size, st.st_mtime_ns)
        if key not in _CHECKED:
            _CHECKED[key] = _input_problem(f, basis, lab)
        if _CHECKED[key]:
            bad.append(_CHECKED[key])
    if bad:
        raise InputLabelError(f"{name}: the initial_state of {len(bad)} files is not the input of the file name:\n  "
                              + "\n  ".join(bad))


def raw_files(name, raw_dir, require_all_inputs=False):
    """Raw data files of a dataset: its per-input files (after the label check) or {name}.mat /
    {name}_*.mat; [] if there are none."""
    per_input = input_files(name, raw_dir)
    flat = pl.find_raw_files(raw_dir, name)
    if per_input and flat:
        raise SystemExit(f"{name}: raw data both as per-input files ({os.path.basename(min(per_input.values()))}, ...) "
                         f"and as {os.path.basename(flat[0])}; keep only one of them")
    if per_input:
        check_input_files(name, per_input)
        if require_all_inputs and len(per_input) < len(INPUT_LABELS):
            p = parse(name)
            missing_in = [file_name(p["gate"], p["input_basis"], lab) for lab in INPUT_LABELS if lab not in per_input]
            raise InputLabelError(f"{name}: missing {len(missing_in)}/{len(INPUT_LABELS)} per-input raw file(s) in "
                                  f"{raw_dir}: {', '.join(missing_in[:6])}{' ...' if len(missing_in) > 6 else ''}")
        return [per_input[lab] for lab in sorted(per_input)]
    return flat


def available(names_, raw_dir, report=None, require_all_inputs=False):
    """The datasets of names_ that have raw data. Datasets whose files fail the label check are
    left out; the messages go to `report` (a list) if given, otherwise they are printed."""
    out, problems = [], []
    for n in names_:
        try:
            if raw_files(n, raw_dir, require_all_inputs=require_all_inputs):
                out.append(n)
        except InputLabelError as exc:
            problems.append(f"{n} left out (input check failed):\n{exc}")
    for msg in problems:
        if report is not None:
            report.append(msg)
        else:
            print(msg, flush=True)
    return out


def unused_files(names_, raw_dir):
    """.mat files of raw_dir that belong to none of the datasets names_."""
    used = set()
    for n in names_:
        used |= set(input_files(n, raw_dir).values()) | set(pl.find_raw_files(raw_dir, n))
    return sorted(os.path.basename(f) for f in os.listdir(raw_dir)
                  if f.endswith(".mat") and os.path.join(raw_dir, f) not in used) if os.path.isdir(raw_dir) else []


# Decoding
def pattern_index(bits):
    """Logical outcomes (shots x 4) -> pattern index o1 o2 o3 o4 read as a binary number (as INPUT_LABELS)."""
    b = np.asarray(bits, dtype=np.int64)
    return b @ (1 << np.arange(b.shape[1] - 1, -1, -1))


def summary_entry(name, c):
    """Summary of one decoded dataset: exp_pipeline.summarize_decoded plus, per input,
    per_input[label] = [shots, all four outputs correct after decoding, all correct before decoding]
    and the counts of the 16 output patterns (output_counts after decoding, output_counts_raw)."""
    s = pl.summarize_decoded(c)
    s.update(parse(name))
    labels = np.array([input_label(b) for b in c["input_bits"]])
    ok = ~np.any(pl.logical_errors(c), axis=1)
    ok_raw = ~np.any(c["obs_true"], axis=1)
    readout = np.asarray(c["logical_readout"], dtype=np.uint8)
    out_dec = pattern_index(readout ^ np.asarray(c["pred"], dtype=np.uint8))
    out_raw = pattern_index(readout)
    s["per_input"], s["output_counts"], s["output_counts_raw"] = {}, {}, {}
    for lab in INPUT_LABELS:
        sel = labels == lab
        if sel.any():
            s["per_input"][lab] = [int(sel.sum()), int(ok[sel].sum()), int(ok_raw[sel].sum())]
            s["output_counts"][lab] = np.bincount(out_dec[sel], minlength=16).tolist()
            s["output_counts_raw"][lab] = np.bincount(out_raw[sel], minlength=16).tolist()
    if "input_in_code_space" in c:
        s["inputs_outside_code_space"] = int((~np.asarray(c["input_in_code_space"], bool)).sum())
    return s


def decode(args, here, names_):
    """Preprocess and decode names_ with the options of exp_pipeline.add_run_args, then write
    {results_dir}/summary_{tag}.json."""
    tag, raw_dir = pl.setup_run(args, here)
    strict = not getattr(args, "allow_missing", False)
    if not args.simulate:
        report = []
        have = available(names_, raw_dir, report=report, require_all_inputs=strict)
        for msg in report:
            print(msg, flush=True)
        missing = [n for n in names_ if n not in have]
        if missing and strict:
            raise SystemExit(f"missing or incomplete raw data in {raw_dir} for: {', '.join(missing)}")
        if missing:
            print(f"no usable raw data for {', '.join(missing)} (skipped)", flush=True)
        if not have:
            raise SystemExit(f"no raw data for the selected datasets in {raw_dir}")
        names_ = have
    rf_fn = lambda n: raw_files(n, raw_dir, require_all_inputs=(strict and not args.simulate))
    decoded = pl.run_datasets(names_, circuit, args, tag, raw_dir, rf_fn)
    entries = {}
    for name, c in decoded.items():
        s = summary_entry(name, c)
        if not args.simulate and strict and not args.max_shots and len(s["per_input"]) < len(INPUT_LABELS):
            raise SystemExit(f"{name}: expected all {len(INPUT_LABELS)} logical inputs, found {len(s['per_input'])}")
        if s.get("inputs_outside_code_space"):
            print(f"  warning: {name}: {s['inputs_outside_code_space']} shots have an input that violates a check "
                  f"of the input basis; their expected outputs are taken in the Pauli frame of the input", flush=True)
        entries[name] = s
        print(f"  {name:10s} shots={s['shots']:6d}  inputs={len(s['per_input']):2d}  all 4 outputs correct: "
              f"{1 - s['P_fail']:.4f} (raw {np.mean(~np.any(c['obs_true'], axis=1)):.4f})", flush=True)
    pl.save_summary(args.results_dir, tag, entries, circuit, "analyze_fidelity.py",
                    args=args, raw_dir=raw_dir, raw_files_fn=rf_fn)


# Classical fidelities
def fidelity(per_input, col):
    """Mean over the inputs of the success probability (col 1: decoded, 2: raw) and its binomial
    error, propagated over the inputs."""
    ps, var = [], []
    for n, *succ in per_input.values():
        p = succ[col - 1] / n
        ps.append(p)
        var.append(p * (1 - p) / n)
    if not ps:
        return None, None
    return float(np.mean(ps)), float(np.sqrt(np.sum(var)) / len(ps))


def _gate_entry(gate, summary):
    g = {}
    for basis in BASES:
        s = summary.get(f"{gate}_{basis}")
        if s is None:
            continue
        g[f"F_{basis}"], g[f"F_{basis}_err"] = fidelity(s["per_input"], 1)
        g[f"F_{basis}_raw"], g[f"F_{basis}_raw_err"] = fidelity(s["per_input"], 2)
        g[f"inputs_{basis}"] = len(s["per_input"])
        g[f"shots_{basis}"] = s["shots"]
        g[f"readout_basis_{basis}"] = s["readout_basis"]
        g[f"per_input_{basis}"] = {k: v[1] / v[0] for k, v in s["per_input"].items()}
        g[f"per_input_err_{basis}"] = {
            k: float(np.sqrt((v[1] / v[0]) * (1 - v[1] / v[0]) / v[0])) for k, v in s["per_input"].items()
        }
        g[f"per_input_raw_{basis}"] = {k: v[2] / v[0] for k, v in s["per_input"].items()}
        g[f"outputs_{basis}"] = {k: (np.array(v) / sum(v)).round(6).tolist() for k, v in s["output_counts"].items()}
        g[f"inputs_outside_code_space_{basis}"] = s.get("inputs_outside_code_space")
        if s.get("inputs_outside_code_space"):
            print(f"warning: {gate}_{basis}: {s['inputs_outside_code_space']} of {s['shots']} shots have an input "
                  f"outside the code space", flush=True)
        if len(s["per_input"]) < 16:
            print(f"warning: {gate}_{basis}: only {len(s['per_input'])} of the 16 inputs present", flush=True)
    return g


def analyze(summary, gates, tag, ref_summary=None, ref_source=None):
    """Per-input reference-normalized fidelities and average gate fidelity of `gates` from summary,
    normalized against the matching input state and input basis of the gate-free reference:
      F_mu(s) = p_mu(s) / p_{ref,mu}(s),
      F_g (`F_gate`) = mean over all 32 basis inputs (16 Z-basis + 16 X-basis) of F_mu(s),
      1 - F_g (`Delta`),
      per logical qubit error: eps_g = 1 - F_g^(1/4) (`Delta_per_qubit`).
    Uncertainties are binomial standard errors propagated through the per-input ratios and mean."""
    out = {"tag": tag, "reference": ref_source, "gates": {}, "truth_tables": {}}
    ref = _gate_entry("ref", ref_summary if ref_summary is not None else summary)
    if ref:
        out["gates"]["ref"] = ref
    for gate in gates:
        if gate != "ref":
            g = _gate_entry(gate, summary)
            if g:
                out["gates"][gate] = g
    for gate in out["gates"]:
        out["truth_tables"][gate] = {b: {lab: input_label(lg.ideal_outputs(gate, b, [int(c) for c in lab]))
                                         for lab in INPUT_LABELS} for b in BASES}
    for gate, g in out["gates"].items():
        if gate == "ref":
            continue
        if not all(f"per_input_{b}" in g and f"per_input_{b}" in ref for b in BASES):
            print(f"warning: {GATE_LABELS[gate]}: normalized fidelity needs Z and X per-input data of gate and ref",
                  flush=True)
            continue
        n_full_basis = len(INPUT_LABELS)
        n_full_total = len(BASES) * n_full_basis
        all_ratios, all_vars, all_raw_ratios = [], [], []
        for basis in BASES:
            p_u_map, e_u_map = g[f"per_input_{basis}"], g[f"per_input_err_{basis}"]
            p_r_map, e_r_map = ref[f"per_input_{basis}"], ref[f"per_input_err_{basis}"]
            pr_u_map, pr_r_map = g[f"per_input_raw_{basis}"], ref[f"per_input_raw_{basis}"]
            common_labs = [lab for lab in INPUT_LABELS if lab in p_u_map and lab in p_r_map]
            norm_map, norm_err_map, norm_raw_map = {}, {}, {}
            b_ratios, b_vars = [], []
            for lab in common_labs:
                pu, eu = p_u_map[lab], e_u_map[lab]
                pr, er = p_r_map[lab], e_r_map[lab]
                r = pu / pr
                sr = r * float(np.hypot(eu / pu, er / pr))
                norm_map[lab] = float(r)
                norm_err_map[lab] = float(sr)
                norm_raw_map[lab] = float(pr_u_map[lab] / pr_r_map[lab])
                b_ratios.append(r)
                b_vars.append(sr ** 2)
                all_ratios.append(r)
                all_vars.append(sr ** 2)
                all_raw_ratios.append(pr_u_map[lab] / pr_r_map[lab])
            g[f"per_input_norm_{basis}"] = norm_map
            g[f"per_input_norm_err_{basis}"] = norm_err_map
            g[f"per_input_norm_raw_{basis}"] = norm_raw_map
            if len(common_labs) < n_full_basis:
                g[f"inputs_norm_{basis}"] = len(common_labs)
            if b_ratios:
                g[f"F_norm_{basis}"] = float(np.mean(b_ratios))
                g[f"F_norm_{basis}_err"] = float(np.sqrt(np.sum(b_vars)) / len(b_ratios))
            else:
                print(f"warning: {GATE_LABELS[gate]} ({basis}): no common logical inputs with reference", flush=True)
        if len(all_ratios) < n_full_total:
            g["inputs_norm"] = len(all_ratios)
            print(f"warning: {GATE_LABELS[gate]}: only {len(all_ratios)}/{n_full_total} normalized inputs present; "
                  f"32-input F_g / eps_g omitted", flush=True)
            continue
        f_gate = float(np.mean(all_ratios))
        f_gate_err = float(np.sqrt(np.sum(all_vars)) / len(all_ratios))
        f_gate_raw = float(np.mean(all_raw_ratios))
        d = float(1.0 - f_gate)
        sd = f_gate_err
        g.update(
            F_gate=f_gate,
            F_gate_err=f_gate_err,
            F_gate_raw=f_gate_raw,
            Delta=d,
            Delta_err=sd,
            Delta_per_qubit=float(1.0 - f_gate ** 0.25),
            Delta_per_qubit_err=float(f_gate_err / 4.0 * f_gate ** -0.75),
            Delta_raw=float(1.0 - f_gate_raw),
        )
    return out


def print_table(out):
    n_full_basis = len(INPUT_LABELS)
    partial = any(
        g.get(f"inputs_{b}", n_full_basis) < n_full_basis or "inputs_norm" in g
        for g in out["gates"].values() for b in BASES if f"inputs_{b}" in g or "inputs_norm" in g
    )
    ref_note = f"; reference: {out['reference']}" if out.get("reference") else ""
    if partial:
        print(f"[{out['tag']}] incomplete input coverage (< 32 normalized inputs): 32-input F_g / eps_g "
              f"omitted ('-'); F_Z and F_X average over available inputs ([n/{n_full_basis}] when incomplete)"
              f"{ref_note}")
    else:
        print(f"[{out['tag']}] per-input reference-normalized fidelities: F_g = mean over 32 inputs of "
              f"p_mu(s) / p_{{ref,mu}}(s); per logical qubit eps_g = 1 - F_g^(1/4){ref_note}")
    col_w = 23 if partial else 16
    print(f"{'gate':>10} {'F_Z':>{col_w}} {'F_X':>{col_w}} {'F_g (norm)':>16} {'1 - F_g':>16} {'eps_g':>16} "
          f"{'1-F_g raw':>11}")
    for gate, g in out["gates"].items():
        def fmt_basis(b):
            k = f"F_{b}"
            if g.get(k) is None:
                return "-"
            val = f"{g[k]:.4f}±{g[k + '_err']:.4f}"
            nb = g.get(f"inputs_{b}", n_full_basis)
            return f"{val} [{nb}/{n_full_basis}]" if nb < n_full_basis else val

        fg = f"{g['F_gate']:.4f}±{g['F_gate_err']:.4f}" if "F_gate" in g else "-"
        dl = f"{g['Delta']:.4f}±{g['Delta_err']:.4f}" if "Delta" in g else "-"
        dq = f"{g['Delta_per_qubit']:.4f}±{g['Delta_per_qubit_err']:.4f}" if "Delta" in g else "-"
        dr = f"{g['Delta_raw']:.4f}" if "Delta" in g else "-"
        print(f"{GATE_LABELS[gate]:>10} {fmt_basis('Z'):>{col_w}} {fmt_basis('X'):>{col_w}} "
              f"{fg:>16} {dl:>16} {dq:>16} {dr:>11}")


# Figures
def plot_fidelity(out, path):
    """F_Z, F_X (bars: decoded, dashes: raw) and, for the gates, Delta_U."""
    import matplotlib.pyplot as plt

    gates = list(out["gates"])
    gd = [g for g in gates if "Delta" in out["gates"][g]]
    ncol = 2 if gd else 1
    widths = [1.2 * len(gates) + 0.6] + ([0.8 * len(gd) + 0.6] if gd else [])
    fig, axes = plt.subplots(1, ncol, figsize=(sum(widths) + 0.4, 2.4), gridspec_kw=dict(width_ratios=widths),
                             squeeze=False)
    ax1 = axes[0, 0]
    x = np.arange(len(gates))
    for k, basis in enumerate(BASES):
        F = [out["gates"][g].get(f"F_{basis}") or np.nan for g in gates]
        E = [out["gates"][g].get(f"F_{basis}_err") or 0 for g in gates]
        R = [out["gates"][g].get(f"F_{basis}_raw") or np.nan for g in gates]
        ax1.bar(x + (k - 0.5) * 0.38, F, 0.36, yerr=E, color=COLORS[basis], label=f"F_{basis}", capsize=1.5,
                error_kw=dict(lw=0.6))
        ax1.plot(x + (k - 0.5) * 0.38, R, "_", color="k", ms=8, mew=1, label="raw" if k == 0 else None)
    ax1.set_xticks(x)
    ax1.set_xticklabels([GATE_LABELS[g] for g in gates])
    ax1.set_xlim(-0.7, len(gates) - 0.3)
    ax1.set_ylabel("Classical fidelity")
    ax1.set_ylim(0, 1)
    ax1.legend(frameon=False, fontsize=6, loc="upper right", ncol=3)
    if gd:
        ax2 = axes[0, 1]
        xd = np.arange(len(gd))
        ax2.bar(xd, [out["gates"][g]["Delta"] for g in gd], 0.5, yerr=[out["gates"][g]["Delta_err"] for g in gd],
                color="#c0392b", capsize=1.5, error_kw=dict(lw=0.6))
        ax2.set_xticks(xd)
        ax2.set_xticklabels([GATE_LABELS[g] for g in gd])
        ax2.set_ylabel("Δ_U = 1 − F_U")
        ax2.axhline(0, color="k", lw=0.5)
        ax2.set_xlim(-0.6, len(gd) - 0.4)
    fig.tight_layout(pad=0.4)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_inputs(out, path):
    """Success probability (all four outputs correct, decoded) of every input."""
    import matplotlib.pyplot as plt

    rows, labels = [], []
    for g, d in out["gates"].items():
        for b in BASES:
            pi = d.get(f"per_input_{b}")
            if pi:
                rows.append([pi.get(lab, np.nan) for lab in INPUT_LABELS])
                labels.append(f"{GATE_LABELS[g]}, {b} input")
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 0.3 * len(rows) + 0.9))
    im = ax.imshow(np.array(rows), vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels)
    ax.set_xticks(range(16))
    ax.set_xticklabels(INPUT_LABELS, rotation=90, fontsize=5.5)
    ax.set_xlabel("logical input b1 b2 b3 b4")
    fig.colorbar(im, ax=ax, label="Pr(all outputs correct)", fraction=0.03)
    fig.tight_layout(pad=0.4)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_outputs(out, gates, path):
    """Pr(o | b) after decoding for every dataset of `gates` (columns: input b, rows: output o; log
    scale); squares: ideal output T_U(b)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Rectangle

    panels = [(g, b) for g in gates if g in out["gates"] for b in BASES if out["gates"][g].get(f"outputs_{b}")]
    if not panels:
        return None
    fig, axes = plt.subplots(1, len(panels), figsize=(2.3 * len(panels) + 0.6, 2.6), squeeze=False)
    for ax, (g, b) in zip(axes[0], panels):
        o = out["gates"][g][f"outputs_{b}"]
        M = np.full((16, 16), np.nan)
        for j, lab in enumerate(INPUT_LABELS):
            if lab in o:
                M[:, j] = o[lab]
        im = ax.imshow(np.clip(M, 1e-4, 1), norm=LogNorm(1e-3, 1), cmap="viridis", origin="lower", aspect="equal")
        tt = out["truth_tables"][g][b]
        for j, lab in enumerate(INPUT_LABELS):
            ax.add_patch(Rectangle((j - 0.5, int(tt[lab], 2) - 0.5), 1, 1, fill=False, ec="#e74c3c", lw=0.6))
        ax.set_title(f"{GATE_LABELS[g]}, {b} input → {out['gates'][g][f'readout_basis_{b}']} readout", fontsize=6.5)
        ax.set_xticks(range(0, 16, 3))
        ax.set_xticklabels([INPUT_LABELS[k] for k in range(0, 16, 3)], fontsize=5)
        ax.set_yticks(range(0, 16, 3))
        ax.set_yticklabels([INPUT_LABELS[k] for k in range(0, 16, 3)], fontsize=5)
        ax.set_xlabel("input b")
    axes[0, 0].set_ylabel("output o")
    fig.colorbar(im, ax=list(axes[0]), label="Pr(o | b)", fraction=0.02, pad=0.02)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return path


# Detection probabilities
GATE_COLORS = {"ref": "#95a5a6", "auto_x": "#2e86c1", "auto_x2": "#8e44ad", "fold_H": "#c0392b"}
REPO = os.path.dirname(os.path.abspath(__file__))


def detection_analysis(gates, raw_dir, ref_raw_dir=None, with_model=True):
    """Detection probabilities of the datasets of `gates` (raw data in raw_dir) and of the
    reference (ref_raw_dir), and for every gate dataset the difference to the reference with the
    same input basis, layer by layer (data and model). Round 1 is the same circuit in all
    experiments, so its difference is the difference between the runs; the final readout adds
    the gate."""
    import detection_utils as du

    sources = [(n, raw_dir) for n in names(gates)]
    if "ref" not in gates and ref_raw_dir:
        sources = [(n, ref_raw_dir) for n in names(("ref",))] + sources
    out = {"datasets": {}, "difference_to_reference": {}}
    for name, folder in sources:
        if not available([name], folder):
            print(f"{name}: no raw data in {folder}, skipped", flush=True)
            continue
        st = du.dataset_stats(name, circuit(name), raw_files(name, folder), with_model)
        st.update(parse(name), raw_dir=os.path.relpath(folder, REPO))
        out["datasets"][name] = st
    for name, st in out["datasets"].items():
        ref = out["datasets"].get(f"ref_{st['input_basis']}")
        if st["gate"] != "ref" and ref:
            out["difference_to_reference"][name] = du.layer_difference(st, ref)
    return out


def print_detection(out):
    import detection_utils as du

    print("mean detection probability per layer (round 1: checks of the input basis vs the prepared state; final "
          "readout: checks of the readout basis vs round 1 through the gate)")
    for st in out["datasets"].values():
        print("  " + du.format_layers(st))
    if out["difference_to_reference"]:
        print("difference to the reference with the same input basis:")
    for name, diff in out["difference_to_reference"].items():
        parts = []
        for l, d in diff.items():
            dm = d["model"]
            m = f" (model {dm if abs(dm) >= 5e-5 else 0.0:+.4f})" if dm is not None else ""
            parts.append(f"{du.LAYER_NAMES[int(l)]}: {d['p']:+.4f}±{d['err']:.4f}{m}")
        print(f"  {name:10s} - ref: " + "   ".join(parts))


def plot_detection(out, path):
    """Detection probability of every detector: rows = input bases, columns = round 1 and final
    readout; bars = datasets (reference grey), dashes = noise model."""
    import matplotlib.pyplot as plt

    import detection_utils as du

    bases = [b for b in BASES if any(st["input_basis"] == b for st in out["datasets"].values())]
    if not bases:
        return None
    nds = max(sum(st["input_basis"] == b for st in out["datasets"].values()) for b in bases)
    fig, axes = plt.subplots(len(bases), 2, figsize=(3.2 + 1.6 * nds, 1.9 * len(bases) + 0.3), squeeze=False)
    for i, b in enumerate(bases):
        sts = [st for st in out["datasets"].values() if st["input_basis"] == b]
        for j, layer in enumerate((1, 2)):
            series, labels = [], None
            for st in sts:
                checks, p, e, m = du.detectors_of_layer(st, layer)
                lab = GATE_LABELS[st["gate"]] + (f": {st['readout_basis']} checks" if layer == 2 else "")
                series.append((lab, GATE_COLORS[st["gate"]], p, e, m))
                labels = labels or ([c[1:] for c in checks] if layer == 2 else checks)
            ax = axes[i, j]
            du.bar_panel(ax, series, labels, f"{b} input: {du.LAYER_NAMES[layer]}")
            ax.set_ylim(0, 0.55 if layer == 2 else 0.35)
            if j == 0:
                ax.set_ylabel("detection probability")
            if layer == 2:
                ax.set_xlabel("check")
    fig.tight_layout(pad=0.4)
    fig.savefig(path)
    plt.close(fig)
    return path


# Outputs of the analysis scripts
def load_reference(ref_results_dir, tag):
    """The decoded reference (summary_{tag}.json of Exp_reference) and its path; None if missing."""
    path = os.path.join(ref_results_dir, f"summary_{tag}.json")
    if not os.path.exists(path):
        print(f"warning: {path} not found (decode Exp_reference first): no reference-normalized F_g / eps_g",
              flush=True)
        return None, path
    with open(path) as f:
        return json.load(f), path


def write_fidelity(out, gates, results_dir, plot=False):
    """fidelity_{tag}.json and the printed table in results_dir."""
    tag = out["tag"]
    path = os.path.join(results_dir, f"fidelity_{tag}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print_table(out)
    print(f"saved {path}")
    if plot:
        from plot_utils import plot_style

        plot_style()
        for p in (plot_fidelity(out, os.path.join(results_dir, f"fig_fidelity_{tag}.pdf")),
                  plot_inputs(out, os.path.join(results_dir, f"fig_fidelity_inputs_{tag}.pdf")),
                  plot_outputs(out, gates, os.path.join(results_dir, f"fig_outputs_{tag}.pdf"))):
            if p:
                print(f"saved {p}")


def write_detection(out, results_dir, tag, plot=True):
    """detection_{tag}.json, the table and fig_detection_{tag}.pdf in results_dir."""
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"detection_{tag}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print_detection(out)
    print(f"saved {path}")
    if plot:
        from plot_utils import plot_style

        plot_style()
        p = plot_detection(out, os.path.join(results_dir, f"fig_detection_{tag}.pdf"))
        if p:
            print(f"saved {p}")


if __name__ == "__main__":       # print the 32 inputs
    for basis in BASES:
        print(f"{basis}-basis inputs (b1b2b3b4: data qubits in {'|1>' if basis == 'Z' else '|->'}; all others in "
              f"{'|0>' if basis == 'Z' else '|+>'})")
        for lab in INPUT_LABELS:
            bits = INPUT_STATES[basis][lab]
            print(f"  {lab}: {' '.join(lg.DATA_NAMES[q] for q in range(lg.N_DATA) if bits[q]) or '-'}")
