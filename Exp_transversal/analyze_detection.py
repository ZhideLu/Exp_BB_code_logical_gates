"""Detection probabilities of the transversal-gate experiments, compared with the memory measured with
them (Exp_data/c) and with the noise model of the decoder. No decoding is needed.

For every dataset the raw readouts are converted into detection events with the circuit of
experiments.detection_circuit, i.e. the detectors of the decoding plus those of Z6 (for the memory
exactly the detectors of Exp_memory), and the probability of every detector (layer, check) is
computed. Datasets (experiments.py):

  memory_{Z|X}_N{N}      memory measured with the gate experiments (Exp_data/c)
  M_memory_N{N}          M-memory, N rounds between HSH and its inverse (Exp_data/b)
  RB_m{m}_seq{s:02d}     RB, sequence s of length m (Exp_data/a, only with a correct seq_id);
                         also pooled over the sequences of each m (RB_m{m}, weighted by shots)

Layers: 1..R = rounds (R = N + 1 for the M-memory, m + 1 for the RB), R + 1 = final data readout;
in layers 1 and R + 1 only the checks of the preparation/readout basis have detectors.
Detector types (experiments.detector_type), set by the transversal gate in front of the layer:
  same   a check compared with the same check one round earlier (layer 1: with the prepared state;
         layer R + 1: with the final data readout). All detectors of the memory are of this type.
  swap   compared with the check of the other type on the same support (after H-type gates)
  mixed  compared with the product of the X and Z checks on the same support (after S-type gates;
         Y^6 = -X^6 Z^6), e.g. the Z checks after HSH in the M-memory
Since the check qubits are not reset, a same detector involves two readouts of one check qubit
(m_r and m_(r-2)), a swap or mixed detector four readouts of two check qubits; swap and mixed
detectors therefore fire more often even without any error of the gate itself. The noise model of
the decoder (dotted lines, "model" in the JSON: the exact detection probabilities of its detector
error model) accounts for this, so data - model is the measure of extra errors; the comparison of
same detectors with the memory (same rounds, layer and check) shows directly whether the gates
change the errors that the detectors see.

Groups: first (layer 1), bulk_same_X, bulk_same_Z, bulk_swap, bulk_mixed (layers 2..R),
final_same, final_swap, final_mixed (layer R + 1).

The datasets were measured in separate runs. same_circuit separates their conditions from the
gates: it compares the RB and the M-memory with the Z memory of the same rounds on layer 1 and on
the same-type detectors before the first physical gate (only virtual-Z gates I, Z, S, S^dag before
them, experiments.memory_identical_rounds), where the circuits are identical, and on the same-type
detectors after a physical gate.

Averages and comparisons leave out Z6 by default (--with-z6 keeps it): Z6 is not used in the
decoding, and after H- and S-type gates its detectors need the unmeasured X6 (a product of five X
checks). The per-detector values in the JSON always include Z6.

Usage:
    python analyze_detection.py                     # every dataset with raw data
    python analyze_detection.py --no-model          # without the noise model

Outputs (detection_results/): detection_{tag}.json, fig_detection_layers_{tag}.pdf (per layer),
fig_detection_checks_{tag}.pdf (per check), fig_detection_scatter_{tag}.pdf (detector by detector).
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
import LG_BB_codes as lg
from plot_utils import plot_style

CHECKS = list(lg.CHECK_NAMES)            # X0..X5 X7 X8 Z0..Z8 (raw-data order)
C_X, C_Z = "#1f6fb4", "#c8372d"          # same-type detectors of X and Z checks
C_SWAP, C_MIXED = "#7d3c98", "#d68910"   # swap and mixed detectors
IGNORED = ("Z6",)                        # left out of the averages and comparisons (see the docstring)
GROUPS = ("first", "bulk_same_X", "bulk_same_Z", "bulk_swap", "bulk_mixed", "final_same", "final_swap", "final_mixed")
LAYER_KEYS = ("X", "Z", "swap", "mixed")   # per layer: same X, same Z, swap (X and Z), mixed (X and Z)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=ex.RAW_DIR)
    ap.add_argument("--results-dir", default=os.path.join(HERE, "detection_results"),
                    help="output folder (default: detection_results/)")
    ap.add_argument("--tag", default="exp")
    ap.add_argument("--no-model", action="store_true", help="no comparison with the noise model")
    ap.add_argument("--no-rb", action="store_true", help="leave out the RB data")
    ap.add_argument("--with-z6", action="store_true", help="keep Z6 in the averages and comparisons")
    ap.add_argument("--no-plot", action="store_true")
    return ap.parse_args()


# Detection probabilities
def group_of(layer, check, rounds, dtype):
    if layer == 1:
        return "first"
    if layer == rounds + 1:
        return f"final_{dtype}"
    return f"bulk_same_{check[0]}" if dtype == "same" else f"bulk_{dtype}"


def layer_key(check, dtype):
    return check[0] if dtype == "same" else dtype


class _Pool:
    """Pooled mean of detection events over the detectors of a group in several datasets (shots
    of different datasets, with different numbers of detectors in the group). Error from the
    per-shot sums, so the correlations between the detectors of a shot are kept."""

    def __init__(self):
        self.s = self.k = self.s2 = self.sk = self.k2 = 0.0
        self.mod_num = self.mod_den = 0.0
        self.detectors = 0

    def add(self, det_cols, model_vals=None):
        n, k = det_cols.shape
        if k == 0 or n == 0:
            return
        S = det_cols.sum(axis=1)
        self.s += S.sum()
        self.k += n * k
        self.s2 += (S ** 2).sum()
        self.sk += k * S.sum()
        self.k2 += n * k ** 2
        self.detectors += k
        if model_vals is not None:
            self.mod_num += n * float(np.sum(model_vals))
            self.mod_den += n * k

    def result(self):
        if not self.k:
            return None
        p = self.s / self.k
        var = max(self.s2 - 2 * p * self.sk + p ** 2 * self.k2, 0.0)
        return dict(p=float(p), err=float(np.sqrt(var) / self.k), detectors=int(self.detectors),
                    model=float(self.mod_num / self.mod_den) if self.mod_den else None)


def model_probabilities(circuit):
    """Detection probability of every detector under the noise model, exactly: the error mechanisms
    of the detector error model are independent, so p_d = (1 - prod_e (1 - 2 p_e)) / 2 over the
    mechanisms e that flip detector d."""
    dem = circuit.detector_error_model()
    prod = np.ones(dem.num_detectors)
    for inst in dem.flattened():
        if inst.type == "error":
            q = 1 - 2 * inst.args_copy()[0]
            for t in inst.targets_copy():
                if t.is_relative_detector_id():
                    prod[t.val] *= q
    return (1 - prod) / 2


def dataset_stats(name, raw_dir, with_model, ignored=IGNORED):
    """Per-detector probabilities and group / layer means of one dataset; also returns the
    detection matrix (shots x detectors, uint8) and the model probabilities for pooling."""
    exp = ex.detection_circuit(name)
    p = ex.parse(name)
    files = ex.raw_files(name, raw_dir)
    det = pl.preprocess(exp, pl.load_raw(files))["detectors"]
    n, R = det.shape[0], exp.num_rounds
    prob = det.mean(axis=0)
    err = np.sqrt(prob * (1 - prob) / n)
    model = model_probabilities(exp.circuit) if with_model else None
    rows = []
    for k, (layer, check) in enumerate(exp.detector_info):
        t = ex.detector_type(name, layer, check)
        rows.append(dict(layer=int(layer), check=check, p=float(prob[k]), err=float(err[k]),
                         model=None if model is None else float(model[k]), type=t, group=group_of(layer, check, R, t)))
    out = dict(name=name, kind=p["kind"], basis=p.get("basis", "Z"), N=p.get("N"), m=p.get("m"), seq=p.get("seq"),
               rounds=R, shots=int(n), files=[os.path.relpath(f, HERE) for f in files], detectors=rows,
               gate_classes={str(k): v for k, v in ex.gate_classes(name).items()},
               memory_identical_rounds=ex.memory_identical_rounds(name),
               any_detection=float(det.any(axis=1).mean()))
    groups, layers = _summaries([(det, model, rows)], R, ignored)
    out.update(groups=groups, layers=layers)
    return out, det, model


def _summaries(items, R, ignored):
    """Group and layer means pooled over items = [(det, model, rows)] with the same rounds R."""
    gp = {g: _Pool() for g in GROUPS}
    lp = {(layer, key): _Pool() for layer in range(1, R + 2) for key in LAYER_KEYS}
    for det, model, rows in items:
        by_g, by_l = {}, {}
        for k, r in enumerate(rows):
            if r["check"] in ignored:
                continue
            by_g.setdefault(r["group"], []).append(k)
            by_l.setdefault((r["layer"], layer_key(r["check"], r["type"])), []).append(k)
        for g, idx in by_g.items():
            gp[g].add(det[:, idx], None if model is None else model[idx])
        for key, idx in by_l.items():
            lp[key].add(det[:, idx], None if model is None else model[idx])
    groups = {g: v for g, v in ((g, p.result()) for g, p in gp.items()) if v}
    layers = {}
    for (layer, key), pool in lp.items():
        res = pool.result()
        if res:
            layers.setdefault(str(layer), {})[key] = res
    return groups, layers


def compare(pairs, types=("same",), ignored=IGNORED):
    """Detector-by-detector comparison of datasets with a reference of the same layer structure:
    pairs = [(new, ref)], detectors matched by (layer, check); only detectors of `types` in new
    (the reference detectors are all of type same). Uncertainty of mean_diff accounts for repeated
    use of the same reference detector across multiple datasets (e.g. the 20 RB sequences of one m)."""
    d, z, pts, md = [], [], [], []
    new_var = 0.0
    ref_uses = {}
    for new, ref in pairs:
        r_idx = {(r["layer"], r["check"]): r for r in ref["detectors"]}
        for r in new["detectors"]:
            q = r_idx.get((r["layer"], r["check"]))
            if q is None or r["type"] not in types or r["check"] in ignored:
                continue
            diff = r["p"] - q["p"]
            sig = np.hypot(r["err"], q["err"])
            d.append(diff)
            z.append(diff / sig if sig > 0 else 0.0)
            pts.append((r["layer"], r["check"], q["p"], r["p"], new["name"]))
            md.append(None if r.get("model") is None or q.get("model") is None else r["model"] - q["model"])
            new_var += r["err"] ** 2
            rkey = (ref["name"], q["layer"], q["check"])
            ref_uses[rkey] = (ref_uses.get(rkey, (0, q["err"]))[0] + 1, q["err"])
    if not d:
        return None
    d, z = np.array(d), np.array(z)
    tot_var = new_var + sum((cnt * err) ** 2 for cnt, err in ref_uses.values())
    worst = int(np.argmax(np.abs(z)))
    out = dict(detectors=int(len(d)), mean_diff=float(d.mean()), mean_diff_err=float(np.sqrt(tot_var) / len(d)),
               mean_abs_diff=float(np.abs(d).mean()),
               rms_z=float(np.sqrt(np.mean(z ** 2))), max_abs_z=float(np.abs(z).max()),
               worst=dict(dataset=pts[worst][4], layer=pts[worst][0], check=pts[worst][1], ref=pts[worst][2],
                          new=pts[worst][3], z=float(z[worst])),
               ratio_of_means=float(np.mean([p[3] for p in pts]) / np.mean([p[2] for p in pts])))
    if all(v is not None for v in md):
        # difference expected from the noise model (e.g. four instead of two readouts for swap and mixed
        # detectors) and the excess of the data over it
        out.update(mean_model_diff=float(np.mean(md)), mean_excess=float(np.mean(d - np.array(md))))
    return out


def excess_by_gate_class(data, ignored=IGNORED):
    """RB and M-memory vs the Z memory with the same rounds, per (segment, class of the gate in front
    of the layer, detector type): mean of p - p_memory over matched detectors (same layer and check,
    layers >= 2), the same difference in the noise model, and the excess of the data over the model."""
    acc = {}
    for x in data.values():
        if x["kind"] not in ("rb", "m_memory"):
            continue
        ref = data.get(f"memory_Z_N{x['rounds']}")
        if ref is None:
            continue
        r_idx = {(r["layer"], r["check"]): r for r in ref["detectors"]}
        for r in x["detectors"]:
            q = r_idx.get((r["layer"], r["check"]))
            if q is None or r["check"] in ignored or r["layer"] == 1 or r.get("model") is None or q.get("model") is None:
                continue
            seg = "final" if r["layer"] == x["rounds"] + 1 else "bulk"
            key = ("RB" if x["kind"] == "rb" else "M-memory", seg, x["gate_classes"][str(r["layer"])], r["type"])
            acc.setdefault(key, []).append((r["p"] - q["p"], r["model"] - q["model"]))
    order = {c: i for i, c in enumerate(ex.CLASSES)}
    rows = []
    for key in sorted(acc, key=lambda k: (k[0] != "RB", k[1] != "bulk", order[k[2]], k[3])):
        a = np.array(acc[key])
        rows.append(dict(experiment=key[0], segment=key[1], gate_class=key[2], type=key[3], detectors=int(len(a)),
                         mean_diff=float(a[:, 0].mean()), mean_model_diff=float(a[:, 1].mean()),
                         mean_excess=float((a[:, 0] - a[:, 1]).mean())))
    return rows


SAME_CIRCUIT_CATEGORIES = ("layer 1", "same, before the first physical gate", "same, after a physical gate")


def compare_same_circuit(data, ignored=IGNORED):
    """RB (pooled over the sequences of each m) and M-memory vs the Z memory of Exp_data/c with the
    same rounds, layer and check, separately for
      layer 1                               round-1 detectors: identical circuits up to there
      same, before the first physical gate  same-type detectors of layers 2..L, L =
                                            experiments.memory_identical_rounds (only diagonal,
                                            virtual-Z gates before them): identical circuits too
      same, after a physical gate           the other same-type detectors of layers 2..R
    Where the circuits are identical, a difference can only come from the conditions of the runs
    (the datasets were measured separately); the same-type detectors after physical gates show
    whether the gates add errors beyond that. Error of the mean difference from the binomial errors
    of the detectors (a reference detector used k times counts k times)."""
    index = {n: {(r["layer"], r["check"]): r for r in x["detectors"]} for n, x in data.items() if x["kind"] == "memory"}
    groups = {}
    for x in data.values():
        if x["kind"] == "rb":
            groups.setdefault(("RB", x["m"]), []).append(x)
        elif x["kind"] == "m_memory":
            groups.setdefault(("M-memory", x["N"]), []).append(x)
    rows = []
    for (exp_name, k), items in sorted(groups.items()):
        R = items[0]["rounds"]
        ref = index.get(f"memory_Z_N{R}")
        if ref is None:
            continue
        acc = {c: [] for c in SAME_CIRCUIT_CATEGORIES}
        for x in items:
            L = x["memory_identical_rounds"]
            for r in x["detectors"]:
                q = ref.get((r["layer"], r["check"]))
                if r["check"] in ignored or q is None:
                    continue
                if r["layer"] == 1:
                    acc["layer 1"].append((r, q))
                elif r["layer"] <= R and r["type"] == "same":
                    acc["same, before the first physical gate" if r["layer"] <= L else "same, after a physical gate"].append((r, q))
        for cat, vals in acc.items():
            if not vals:
                continue
            d = np.array([r["p"] - q["p"] for r, q in vals])
            uses = {}
            for _, q in vals:
                key = (q["layer"], q["check"])
                uses[key] = (uses.get(key, (0, q["err"]))[0] + 1, q["err"])
            var = sum(r["err"] ** 2 for r, _ in vals) + sum((c * e) ** 2 for c, e in uses.values())
            row = dict(experiment=exp_name, m_or_N=k, rounds=R, category=cat, detectors=int(len(d)),
                       reference=f"memory_Z_N{R}", mean_diff=float(d.mean()), err=float(np.sqrt(var) / len(d)))
            if all(r.get("model") is not None and q.get("model") is not None for r, q in vals):
                md = np.array([r["model"] - q["model"] for r, q in vals])
                row.update(mean_model_diff=float(md.mean()), mean_excess=float((d - md).mean()))
            rows.append(row)
    return rows


def analyze(args):
    names = ex.mmem_names() + ex.memory_names()
    report = []
    if not args.no_rb:
        names = ex.rb_names() + names
    names = ex.available(names, args.raw_dir, report)
    for msg in report:
        print(msg, flush=True)
    if not names:
        raise SystemExit(f"no raw data found in {args.raw_dir}")
    ignored = () if args.with_z6 else IGNORED
    data, rb_items = {}, {}
    for name in names:
        st, det, model = dataset_stats(name, args.raw_dir, not args.no_model, ignored)
        data[name] = st
        if st["kind"] == "rb":
            rb_items.setdefault(st["m"], []).append((det, model, st["detectors"], st["shots"], name))
        else:
            print(f"  {name:18s} rounds={st['rounds']}  shots={st['shots']:6d}", flush=True)
    pooled = {}
    for m, items in sorted(rb_items.items()):
        R = m + 1
        groups, layers = _summaries([(d, mo, rows) for d, mo, rows, _, _ in items], R, ignored)
        pooled[f"RB_m{m}"] = dict(name=f"RB_m{m}", kind="rb_pooled", basis="Z", m=m, rounds=R,
                                  shots=int(sum(s for *_, s, _ in items)), sequences=[nm for *_, nm in items],
                                  groups=groups, layers=layers)
        print(f"  RB_m{m:<15d} rounds={R}  shots={pooled[f'RB_m{m}']['shots']:6d}  ({len(items)} sequences)", flush=True)
    comparisons = []
    for name, d in data.items():
        if d["kind"] == "m_memory" and f"memory_Z_N{d['rounds']}" in data:
            ref = f"memory_Z_N{d['rounds']}"
            for t in ("same", "mixed"):
                c = compare([(d, data[ref])], (t,), ignored)
                if c:
                    comparisons.append(dict(new=name, ref=ref, types=t, **c))
    for m, items in sorted(rb_items.items()):
        ref = f"memory_Z_N{m + 1}"
        if ref not in data:
            continue
        for t in ("same", "swap", "mixed"):
            c = compare([(data[nm], data[ref]) for *_, nm in items], (t,), ignored)
            if c:
                comparisons.append(dict(new=f"RB_m{m}", ref=ref, types=t, **c))
    return dict(tag=args.tag, model=not args.no_model, noise=lg.NoiseParams().to_dict(), ignored=list(ignored),
                skipped=report, datasets=data, rb_pooled=pooled, comparisons=comparisons,
                same_circuit=compare_same_circuit(data, ignored), excess_by_gate_class=excess_by_gate_class(data, ignored))


# Tables
def _fmt(g):
    if not g:
        return "-"
    s = f"{g['p']:.3f}"
    if g.get("model") is not None:
        s += f" ({g['model']:.3f})"
    return s


def print_tables(out):
    print(f"\nMean detection probability per group of detectors (without {', '.join(out['ignored']) or 'nothing'}); "
          f"in brackets: noise model of the decoder")
    print("first = layer 1; bulk = layers 2..R; final = layer R+1. same / swap / mixed: see the docstring")
    print(f"{'dataset':18s} {'R':>2} {'shots':>7}  " + " ".join(f"{g.replace('_', ' '):>13}" for g in GROUPS))
    order = sorted([d for d in out["datasets"].values() if d["kind"] != "rb"],
                   key=lambda d: (["memory", "m_memory"].index(d["kind"]), d["basis"], d["rounds"]))
    order += list(out["rb_pooled"].values())
    for d in order:
        g = d["groups"]
        print(f"{d['name']:18s} {d['rounds']:>2} {d['shots']:>7}  " + " ".join(f"{_fmt(g.get(c)):>13}" for c in GROUPS))
    print("\nDetector-by-detector comparison (new - reference, same rounds, layer and check): mean diff, the same "
          "difference in the noise model and the excess of the data over it, mean |diff|, rms of z = diff/sigma, "
          "largest |z|, ratio of the mean probabilities")
    for c in out["comparisons"]:
        w = c["worst"]
        mod = (f"  model diff={c['mean_model_diff']:+.4f}  excess={c['mean_excess']:+.4f}"
               if "mean_excess" in c else "")
        print(f"  {c['new']:16s} vs {c['ref']:16s} [{c['types']:5s}] n={c['detectors']:4d}  "
              f"mean diff={c['mean_diff']:+.4f}±{c['mean_diff_err']:.4f}{mod}  "
              f"mean|diff|={c['mean_abs_diff']:.4f}  rms z={c['rms_z']:.2f}  max|z|={c['max_abs_z']:.1f} "
              f"(layer {w['layer']} {w['check']}: {w['ref']:.3f} -> {w['new']:.3f})  ratio={c['ratio_of_means']:.3f}")
    if out.get("same_circuit"):
        print("\nRB and M-memory vs the Z memory with the same rounds, layer and check: layer 1 and the same-type detectors "
              "before the first physical gate\n  (only virtual-Z gates before them: identical circuits, so a difference "
              "comes from the runs), and the same-type detectors after a physical gate")
        print(f"  {'experiment':10s} {'m/N':>3s} {'category':37s} {'n':>5s} {'data diff':>17s} {'model diff':>11s} "
              f"{'excess':>8s}")
        for r in out["same_circuit"]:
            mod = (f"{r['mean_model_diff']:+11.4f} {r['mean_excess']:+8.4f}" if "mean_excess" in r else f"{'-':>11s} {'-':>8s}")
            print(f"  {r['experiment']:10s} {r['m_or_N']:>3d} {r['category']:37s} {r['detectors']:5d} "
                  f"{r['mean_diff']:+9.4f} ± {r['err']:.4f} {mod}")
    if out.get("excess_by_gate_class"):
        print("\nRB and M-memory vs the Z memory with the same rounds, layer and check (layers >= 2), by the class of the "
              "gate in front of the layer (time order):\n  excess = (p - p_memory) - (model - model_memory), i.e. the "
              "extra detection probability beyond what the noise model expects for this detector type")
        print(f"  {'experiment':10s} {'segment':7s} {'class':6s} {'type':6s} {'n':>5s} {'data diff':>10s} {'model diff':>11s} "
              f"{'excess':>8s}")
        for r in out["excess_by_gate_class"]:
            print(f"  {r['experiment']:10s} {r['segment']:7s} {r['gate_class']:6s} {r['type']:6s} {r['detectors']:5d} "
                  f"{r['mean_diff']:+10.4f} {r['mean_model_diff']:+11.4f} {r['mean_excess']:+8.4f}")
    for msg in out.get("skipped") or []:
        print("\n" + msg)


# Figures
def _layer_curve(d, key, gaps=False):
    """Layers that have detectors of `key`, with p, err, model; gaps=True inserts NaN between
    non-consecutive layers so that lines are not drawn across layers without such detectors."""
    xs = sorted(int(k) for k, v in d["layers"].items() if key in v)
    cols = ([d["layers"][str(x)][key]["p"] for x in xs], [d["layers"][str(x)][key]["err"] for x in xs],
            [d["layers"][str(x)][key]["model"] for x in xs])
    if not gaps:
        return (xs,) + cols
    out_x, out = [], [[], [], []]
    for i, x in enumerate(xs):
        if i and x != xs[i - 1] + 1:
            out_x.append(np.nan)
            for o in out:
                o.append(np.nan)
        out_x.append(x)
        for o, c in zip(out, cols):
            o.append(np.nan if c[i] is None else c[i])
    return (out_x,) + tuple(out)


def _save(fig, results_dir, stem):
    path = os.path.join(results_dir, stem + ".pdf")
    fig.savefig(path)
    return path


def _find(out, kind, basis, rounds):
    if kind == "rb":
        return next((d for d in out["rb_pooled"].values() if d["rounds"] == rounds), None)
    return next((d for d in out["datasets"].values() if d["kind"] == kind and d["basis"] == basis
                 and d["rounds"] == rounds), None)


def _rows_of_figure(out):
    kinds = {(d["kind"], d["basis"]) for d in out["datasets"].values()}
    rows = []
    for basis in "ZX":
        if ("memory", basis) in kinds:
            rows.append(("memory", basis, None, f"{basis} memory"))
    if ("m_memory", "Z") in kinds:
        rows.append(("m_memory", "Z", "memory", "M-memory"))
    if out["rb_pooled"]:
        k = {len(d["sequences"]) for d in out["rb_pooled"].values()}
        rows.append(("rb", "Z", "memory", f"RB ({k.pop() if len(k) == 1 else 'all'} sequences pooled)"))
    return rows


KEY_STYLE = {"X": (C_X, "s", "X checks, same"), "Z": (C_Z, "s", "Z checks, same"),
             "swap": (C_SWAP, "^", "swap (after H-type gate)"), "mixed": (C_MIXED, "D", "mixed (after S-type gate)")}


def plot_layers(out, results_dir):
    """Per layer: mean over the same-type detectors of the X and of the Z checks, and over the swap
    and the mixed detectors; for the M-memory and the RB the Z memory with the same rounds with open
    markers; the model dotted."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    rows = _rows_of_figure(out)
    Rs = sorted({d["rounds"] for d in out["datasets"].values() if d["kind"] in ("memory", "m_memory", "rb")})
    fig, axes = plt.subplots(len(rows), len(Rs), figsize=(1.6 * len(Rs) + 0.4, 1.85 * len(rows) + 0.3), sharey=True,
                             squeeze=False)
    for i, (kind, basis, ref_kind, title) in enumerate(rows):
        for j, R in enumerate(Rs):
            ax = axes[i, j]
            new, ref = _find(out, kind, basis, R), (_find(out, ref_kind, basis, R) if ref_kind else None)
            if kind == "m_memory":
                for lx, txt in ((2, "HSH"), (R + 1, "HSH$^{-1}$")):
                    ax.axvspan(lx - 0.35, lx + 0.35, color="0.91", lw=0, zorder=0)
                    right = lx == R + 1
                    ax.text(lx + 0.45 if right else lx, 0.595, txt, ha="right" if right else "center", va="top",
                            fontsize=5.2, color="0.35")
            for key in LAYER_KEYS:
                col, mk, _ = KEY_STYLE[key]
                same = key in ("X", "Z")
                if ref and same:
                    x, y, e, _ = _layer_curve(ref, key, gaps=True)
                    ax.errorbar(x, y, e, fmt="o--", ms=2.6, mfc="white", color=col, lw=0.5, mew=0.6, capsize=0, alpha=0.8)
                if new:
                    x, y, e, mod = _layer_curve(new, key, gaps=same)
                    if not x:
                        continue
                    ax.errorbar(x, y, e, fmt=mk, ls="-" if same else "none", ms=2.8, color=col, lw=0.8, capsize=0)
                    if not all(v is None or (isinstance(v, float) and np.isnan(v)) for v in mod):
                        mod = [np.nan if v is None else v for v in mod]
                        ax.plot(x, mod, ":" if same else "_", color=col, lw=0.8, ms=6, mew=1.0)
            ax.set_xticks(range(1, R + 2))
            ax.set_xlim(0.5, R + 1.5)
            ax.set_ylim(0, 0.6)
            ax.grid(axis="y", lw=0.3, color="0.88")
            if new is None:
                ax.text(0.5, 0.88, "no data", transform=ax.transAxes, ha="center", color="0.5", fontsize=6.5)
            n_label = {"m_memory": f"N = {R - 1}", "rb": f"m = {R - 1}"}.get(kind, f"N = {R}")
            ax.set_title(f"{title}, {n_label}", fontsize=6.3, pad=2)
            if i == len(rows) - 1:
                ax.set_xlabel("detection layer")
            if j == 0:
                ax.set_ylabel("detection probability")
    handles = [Line2D([], [], color=KEY_STYLE[k][0], marker=KEY_STYLE[k][1], ms=3, lw=0.8 if k in ("X", "Z") else 0)
               for k in LAYER_KEYS]
    labels = [KEY_STYLE[k][2] for k in LAYER_KEYS]
    handles += [Line2D([], [], color="k", marker="o", mfc="white", ms=3, lw=0.5, ls="--"),
                Line2D([], [], color="k", lw=0.8, ls=":")]
    labels += ["Z memory (reference in the M-memory and RB rows)", "noise model (dotted / bars)"]
    fig.legend(handles, labels, fontsize=5.5, frameon=False, loc="lower center", ncol=3, handlelength=2.2)
    ign = out.get("ignored") or []
    fig.suptitle("mean detection probability per layer" + (f" (without {', '.join(ign)})" if ign else ""), fontsize=7,
                 y=0.997)
    fig.tight_layout(pad=0.4, h_pad=0.6, w_pad=0.3, rect=(0, 0.06, 1, 0.985))
    p = _save(fig, results_dir, f"fig_detection_layers_{out['tag']}")
    plt.close(fig)
    return p


def _pooled_per_check(datasets, groups):
    """Per check: detection probability averaged over the detectors of `groups` in the datasets,
    weighted by the shots (NaN for checks without such detectors)."""
    num, den, var = np.zeros(len(CHECKS)), np.zeros(len(CHECKS)), np.zeros(len(CHECKS))
    for d in datasets:
        for r in d["detectors"]:
            if r["group"] in groups:
                k = CHECKS.index(r["check"])
                num[k] += d["shots"] * r["p"]
                den[k] += d["shots"]
                var[k] += (d["shots"] * r["err"]) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den, np.sqrt(var) / den


def _matched_diff_per_check(pairs, types, layers=None):
    """Per check: mean of p_new - p_ref over matched detectors (same rounds, layer, check) of the
    given types, and its error (accounting for repeated use of the same reference detector across
    multiple datasets, e.g. the 20 RB sequences of each m)."""
    diffs = {c: [] for c in CHECKS}
    new_var = {c: 0.0 for c in CHECKS}
    ref_uses = {c: {} for c in CHECKS}
    for new, ref in pairs:
        r_idx = {(r["layer"], r["check"]): r for r in ref["detectors"]}
        for r in new["detectors"]:
            q = r_idx.get((r["layer"], r["check"]))
            if q is None or r["type"] not in types or (layers and not layers(r["layer"], new["rounds"])):
                continue
            chk = r["check"]
            diffs[chk].append(r["p"] - q["p"])
            new_var[chk] += r["err"] ** 2
            rkey = (ref["name"], q["layer"], chk)
            ref_uses[chk][rkey] = (ref_uses[chk].get(rkey, (0, q["err"]))[0] + 1, q["err"])
    m, e = [], []
    for chk in CHECKS:
        n_d = len(diffs[chk])
        if not n_d:
            m.append(np.nan)
            e.append(np.nan)
        else:
            tot_var = new_var[chk] + sum((cnt * err) ** 2 for cnt, err in ref_uses[chk].values())
            m.append(float(np.mean(diffs[chk])))
            e.append(float(np.sqrt(tot_var) / n_d))
    return np.array(m), np.array(e)


def plot_checks(out, results_dir):
    """Left: per-check detection probability of the Z and X memory, layers 2..R pooled over the
    numbers of rounds; right: per-check difference to the Z memory on matched same-type
    detectors (and the mixed detectors of the M-memory)."""
    import matplotlib.pyplot as plt

    data = out["datasets"]
    vals = list(data.values())
    Rs = sorted({d["rounds"] for d in vals if d["kind"] == "memory"})
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.5))
    x = np.arange(len(CHECKS))
    ax = axes[0]
    for basis, mk, mfc, col, dx in (("Z", "s", None, "k", -0.13), ("X", "o", "white", "0.35", 0.13)):
        ds = [d for d in vals if d["kind"] == "memory" and d["basis"] == basis]
        if not ds:
            continue
        p, e = _pooled_per_check(ds, ("bulk_same_X", "bulk_same_Z"))
        ok = ~np.isnan(p)
        ax.errorbar(x[ok] + dx, p[ok], e[ok], fmt=mk, ms=3.2, color=col, mfc=mfc or col, mew=0.6, lw=0.6,
                    capsize=0, label=f"{basis} memory")
    ax.set_ylim(0, 0.5)
    ax.set_title(f"memory, layers 2..R ({min(Rs)}-{max(Rs)} rounds)" if Rs else "memory", fontsize=6.5, pad=2)
    ax.legend(fontsize=5.5, frameon=False, loc="lower left")
    ax.set_ylabel("detection probability")
    ax = axes[1]
    bulk = lambda layer, R: 2 <= layer <= R
    series = []
    mm = [(d, data[f"memory_Z_N{d['rounds']}"]) for d in vals
          if d["kind"] == "m_memory" and f"memory_Z_N{d['rounds']}" in data]
    series.append((mm, ("same",), bulk, "0.25", "^", None, -0.13, "M-memory - Z memory, same"))
    series.append((mm, ("mixed",), lambda layer, R: layer == 2, C_MIXED, "D", "white", 0.0,
                   "M-memory - Z memory, mixed (layer 2)"))
    rb = [(d, data[f"memory_Z_N{d['rounds']}"]) for d in vals
          if d["kind"] == "rb" and f"memory_Z_N{d['rounds']}" in data]
    series.append((rb, ("same",), bulk, "k", "s", None, 0.13, "RB - Z memory, same (all m, sequences)"))
    for pairs, types, layers, col, mk, mfc, dx, label in series:
        if not pairs:
            continue
        m, e = _matched_diff_per_check(pairs, types, layers)
        ok = ~np.isnan(m)
        ax.errorbar(x[ok] + dx, m[ok], e[ok], fmt=mk, ms=2.8, color=col, mfc=mfc or col, mew=0.6, lw=0.6, capsize=0,
                    label=label)
    ax.axhline(0, color="0.4", lw=0.6)
    ax.set_ylim(-0.15, 0.15)
    ax.set_title("difference on matched detectors, layers 2..R", fontsize=6.5, pad=2)
    ax.legend(fontsize=5, frameon=False, loc="upper left", ncol=1, handletextpad=0.2)
    ax.set_ylabel("difference of detection probability")
    for a in axes:
        a.axvspan(-0.5, 7.5, color="#eaf1f8", lw=0, zorder=0)
        a.axvspan(CHECKS.index("Z6") - 0.5, CHECKS.index("Z6") + 0.5, color="0.92", lw=0, zorder=0)
        a.set_xticks(x)
        a.set_xticklabels(CHECKS, fontsize=5.5, rotation=90)
        a.set_xlim(-0.5, len(CHECKS) - 0.5)
        a.grid(axis="y", lw=0.3, color="0.88")
    fig.tight_layout(pad=0.4, w_pad=0.8)
    p = _save(fig, results_dir, f"fig_detection_checks_{out['tag']}")
    plt.close(fig)
    return p


def plot_scatter(out, results_dir):
    """Detector by detector: M-memory vs Z memory; RB vs Z memory (same rounds, layer and check)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    data = out["datasets"]
    ignored = set(out.get("ignored") or [])
    panels = [("m_memory", "Z memory", "M-memory", "same rounds, layer and check"),
              ("rb", "Z memory", "RB, every sequence", "same rounds, layer and check")]
    panels = [p for p in panels if any(d["kind"] == p[0] for d in data.values())]
    if not panels:
        return None
    style = {"X": (C_X, "o", C_X), "Z": (C_Z, "o", C_Z), "swap": (C_SWAP, "^", "white"),
             "mixed": (C_MIXED, "D", "white")}                     # color, marker, face color
    fig, axes = plt.subplots(1, len(panels), figsize=(2.55 * len(panels) + 0.3, 2.75), squeeze=False)
    for ax, (which, xl, yl, title) in zip(axes[0], panels):
        pts = {k: [] for k in style}                              # (x, y, xerr, yerr) per style
        for d in data.values():
            if d["kind"] != which:
                continue
            ref = data.get(f"memory_Z_N{d['rounds']}")
            if ref is None:
                continue
            r_idx = {(r["layer"], r["check"]): r for r in ref["detectors"]}
            for r in d["detectors"]:
                q = r_idx.get((r["layer"], r["check"]))
                if q is None or r["check"] in ignored:
                    continue
                pts[r["check"][0] if r["type"] == "same" else r["type"]].append((q["p"], r["p"], q["err"], r["err"]))
        for k, v in pts.items():
            if v:
                x, y, xe, ye = np.array(v).T
                col, mk, mfc = style[k]
                ax.errorbar(x, y, ye, xe, fmt=mk, ms=2.0 if which == "rb" else 2.4, color=col, mfc=mfc, mew=0.4,
                            lw=0.3, alpha=0.55 if which == "rb" else 0.8, capsize=0)
        ax.plot([0, 0.6], [0, 0.6], color="0.4", lw=0.6)
        ax.set_xlim(0, 0.6)
        ax.set_ylim(0, 0.6)
        ax.set_aspect("equal")
        ax.grid(lw=0.3, color="0.9")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(title, fontsize=6.3, pad=2)
    axes[0, 0].legend([Line2D([], [], marker="o", ls="", color=C_X, ms=3), Line2D([], [], marker="o", ls="", color=C_Z, ms=3),
                       Line2D([], [], marker="^", ls="", color=C_SWAP, mfc="white", ms=3),
                       Line2D([], [], marker="D", ls="", color=C_MIXED, mfc="white", ms=3)],
                      ["X checks, same", "Z checks, same", "swap", "mixed"], fontsize=5.5, frameon=False, loc="upper left")
    if ignored:
        fig.text(0.5, 0.005, f"without {', '.join(sorted(ignored))}", ha="center", fontsize=5.5, color="0.4")
    fig.tight_layout(pad=0.4, w_pad=1.0, rect=(0, 0.02, 1, 1))
    p = _save(fig, results_dir, f"fig_detection_scatter_{out['tag']}")
    plt.close(fig)
    return p


def main():
    args = parse_args()
    os.makedirs(args.results_dir, exist_ok=True)
    print("detection probabilities:", flush=True)
    out = analyze(args)
    path = os.path.join(args.results_dir, f"detection_{args.tag}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print_tables(out)
    print(f"\nsaved {path}")
    if not args.no_plot:
        plot_style()
        for fn in (plot_layers, plot_checks, plot_scatter):
            path = fn(out, args.results_dir)
            if path:
                print(f"saved {path}")


if __name__ == "__main__":
    main()
