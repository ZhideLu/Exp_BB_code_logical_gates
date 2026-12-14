"""Detection probabilities of the single-round experiments (Exp_reference, Exp_automorphism, Exp_fold,
Exp_GHZ_Bell), without decoding: the probability of every detector (layer 1 = the QEC round,
layer 2 = the final readout), the mean of each layer, and the same quantities of the noise model of
the decoder (exactly, from its detector error model).
"""

import os

import numpy as np

import exp_pipeline as pl

LAYER_NAMES = {1: "round 1", 2: "final readout"}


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


def dataset_stats(name, exp, files, with_model=True):
    """Detection probabilities of one dataset: per detector (layer, check, p, err, model) and per
    layer (mean over its detectors; err from the spread over the shots)."""
    det = pl.preprocess(exp, pl.load_raw(files))["detectors"]
    n = det.shape[0]
    prob = det.mean(axis=0)
    err = np.sqrt(prob * (1 - prob) / n)
    model = model_probabilities(exp.circuit) if with_model else None
    layer = np.array([int(l) for l, _ in exp.detector_info])
    rows = [dict(layer=int(l), check=str(c), p=float(prob[k]), err=float(err[k]),
                 model=None if model is None else float(model[k])) for k, (l, c) in enumerate(exp.detector_info)]
    layers = {}
    for l in sorted(set(layer.tolist())):
        sel = layer == l
        frac = det[:, sel].mean(axis=1)
        layers[str(l)] = dict(p=float(frac.mean()), err=float(frac.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
                              model=None if model is None else float(model[sel].mean()), detectors=int(sel.sum()))
    return dict(name=name, shots=int(n), files=[os.path.basename(f) for f in files],
                any_detection=float(det.any(axis=1).mean()), detectors=rows, layers=layers)


def layer_difference(a, b):
    """Layer means of dataset a minus those of dataset b (data and model), for the layers of both."""
    out = {}
    for l, da in a["layers"].items():
        db = b["layers"].get(l)
        if db is None:
            continue
        out[l] = dict(p=da["p"] - db["p"], err=float(np.hypot(da["err"], db["err"])),
                      model=None if da["model"] is None or db["model"] is None else da["model"] - db["model"])
    return out


def detectors_of_layer(stats, layer):
    """(checks, p, err, model) of the detectors of one layer."""
    rows = [r for r in stats["detectors"] if r["layer"] == layer]
    model = [r["model"] for r in rows]
    return ([r["check"] for r in rows], np.array([r["p"] for r in rows]), np.array([r["err"] for r in rows]),
            None if any(m is None for m in model) else np.array(model))


def format_layers(stats):
    """One line per dataset: shots, mean detection probability of each layer (model) and the
    fraction of shots with any detection event."""
    parts = []
    for l, d in stats["layers"].items():
        m = f" (model {d['model']:.4f})" if d["model"] is not None else ""
        parts.append(f"{LAYER_NAMES.get(int(l), 'layer ' + l)}: {d['p']:.4f}±{d['err']:.4f}{m}")
    return (f"{stats['name']:12s} shots={stats['shots']:6d}  " + "   ".join(parts)
            + f"   any detection: {stats['any_detection']:.3f}")


def bar_panel(ax, series, labels, title=None, legend=True):
    """Grouped bars, one group per detector (labels): series = [(label, color, p, err, model)], model
    (black dashes) may be None."""
    k = len(series)
    w = 0.8 / max(k, 1)
    x = np.arange(len(labels))
    for i, (lab, col, p, e, m) in enumerate(series):
        xi = x - 0.4 + w * (i + 0.5)
        ax.bar(xi, p, w * 0.9, yerr=e, color=col, label=lab, capsize=0.6, error_kw=dict(lw=0.4))
        if m is not None:
            ax.plot(xi, m, "_", color="k", ms=max(2.0, 9.0 / k), mew=0.8, label="model" if i == 0 else None)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=5.5, rotation=90 if max((len(s) for s in labels), default=0) > 3 else 0)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    if title:
        ax.set_title(title, fontsize=6.5)
    if legend:
        ax.legend(frameon=False, fontsize=5, loc="upper left", ncol=min(k + 1, 4))
