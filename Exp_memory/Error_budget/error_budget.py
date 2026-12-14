"""Logical error budget of the memory experiment, following Wang et al., Nat. Phys. 22, 308 (2026) (and
Methods, "Logical error budget"): each error type is removed from the noise model in turn, the memory experiment is simulated
and decoded again, and the reduction of the logical error per logical qubit per cycle, eps_L, relative
to the full model is the contribution of that type; the reductions are normalized over the types.

Full model: the simulation of ../Pauli_simulation/Pauli_sim.py,
../Pauli_simulation/Sim_results/logical_error_sim_{basis}_{decoding}.json (exp_circuit.NoiseParams(), the
priors with which the experiment is decoded; decoded like the experiment). It must have been made with
the current exp_circuit.NoiseParams().

Models without one error type (parameters of exp_circuit.NoiseParams set to zero):

  noDD        DD                  p_DD
  noReadout   readout             p_check_misclassify, p_check_readout, p_data_misclassify, p_data_readout
  noIdle      idle                p_idle
  no1Q        single-qubit gate   p_sq
  noCZ        CZ                  p_cz

They are sampled from their detector error models (10000 shots per N) and decoded like the experiment
with the priors of the same model: decode_condition() of ../decode_experiment.py (Relay-BP with the
settings of the experiment, MIP for the shots on which Relay-BP does not converge, at most 300 s per
shot and then the best feasible solution found, checkpoints). eps_L
of every model is fitted over the N of the fit of the full model (N = 2..6) with fit_logical_error() of
LG_BB_codes.py.

The budget shown (here and in Fig. 2e) is that of eps_L averaged over the Z and X bases, as reported in
the manuscript: eps_L of every model is averaged over the two bases, then reduced and normalized. The
budgets of the single bases stay in the JSON.

Steps
-----
run      sample and decode the five models -> Budget_results/ (checkpoints
         Budget_results/{model}_{basis}_{decoding}/N{N}_decoded.mat: an interrupted run resumes;
         logical_error_{model}_{basis}_{decoding}.json per model)
analyze  eps_L of every model, the reductions and the normalized budget, per basis and averaged over
         the bases, with errors from a parametric bootstrap of P_L(N) -> error_budget_{decoding}.json and
         fig_error_budget_{decoding}.pdf.
         Also the detection budget: mean detection probability of the bulk layers 2..N of the X- and
         Z-type checks (both bases, N = 6), full model from ../Pauli_simulation/Sim_data, the others
         from DEM samples.

main.ipynb runs both steps and shows the result.

Usage
-----
    python error_budget.py run                               # 5 models x Z, X x N = 2..6, 10000 shots
    python error_budget.py run --workers 100 --chunk 5000    # many-core server
    python error_budget.py run --models noCZ,noDD --basis Z  # part of the runs
    python error_budget.py analyze
"""

import argparse
import dataclasses
import json
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))     # Exp_memory/Error_budget
MEMORY = os.path.dirname(HERE)                          # Exp_memory
PAULI = os.path.join(MEMORY, "Pauli_simulation")
REPO = os.path.dirname(MEMORY)
sys.path.insert(0, MEMORY)
import decode_experiment as de    # puts Exp_memory and the repository on sys.path

ec = de.ec
RESULTS = os.path.join(HERE, "Budget_results")
FULL_RESULTS = os.path.join(PAULI, "Sim_results")      # full model: Pauli_sim.py decode
FULL_DATA = os.path.join(PAULI, "Sim_data")            # full model: Pauli_sim.py generate

# error type -> (model tag, fields of exp_circuit.NoiseParams set to zero)
ERROR_TYPES = {
    "CZ": ("noCZ", ("p_cz",)),
    "DD": ("noDD", ("p_DD",)),
    "readout": ("noReadout", ("p_check_misclassify", "p_check_readout", "p_data_misclassify", "p_data_readout")),
    "single-qubit gate": ("no1Q", ("p_sq",)),
    "idle": ("noIdle", ("p_idle",)),
}
MODELS = [tag for tag, _ in ERROR_TYPES.values()]       # the models simulated here
SEED_OFFSET = {"noDD": 1, "noReadout": 2, "noIdle": 3, "no1Q": 4, "noCZ": 5}
FIGURE_TYPES = ["CZ", "single-qubit gate", "DD", "idle", "readout"]  # bottom to top, as Fig. 2e
SHORT = {"CZ": "CZ", "single-qubit gate": "1Q", "DD": "DD", "idle": "idle", "readout": "readout"}  # names in the figure
COLORS = {"CZ": "#2a78d6", "DD": "#5f6b77", "readout": "#eda100",
          "single-qubit gate": "#8fb9ee", "idle": "#aab2bb"}      # as figures/scripts/common.py SRC


def check_error_types():
    """Every nonzero parameter of exp_circuit.NoiseParams belongs to exactly one error type."""
    base = ec.NoiseParams()
    covered = [f for _, fields in ERROR_TYPES.values() for f in fields]
    names = {f.name for f in dataclasses.fields(base)}
    assert len(covered) == len(set(covered)) and set(covered) <= names, "error types do not match NoiseParams"
    missing = sorted(n for n in names - set(covered) if getattr(base, n))
    if missing:
        raise SystemExit(f"NoiseParams {missing} belong to no error type of error_budget.py")


def model_noise(model):
    """exp_circuit.NoiseParams() with the parameters of the removed error type set to zero."""
    fields = dict(ERROR_TYPES.values())[model]
    return dataclasses.replace(ec.NoiseParams(), **{f: 0.0 for f in fields})


def model_seed(seed, model, basis):
    """Seed of a model and basis; decode_condition() adds N."""
    return seed + 1000 * SEED_OFFSET[model] + (0 if basis == "Z" else 500)


def parse_list(text, allowed, what):
    if text.strip() == "all":
        return list(allowed)
    items = [x.strip() for x in text.split(",") if x.strip()]
    bad = [x for x in items if x not in allowed]
    if not items or bad:
        raise SystemExit(f"invalid {what} {bad or text!r}; choose from {', '.join(allowed)}")
    return items


def parse_cycles(text):
    out = set()
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            a, b = (int(x) for x in part.split("-"))
            out.update(range(a, b + 1))
        elif part:
            out.add(int(part))
    if not out or min(out) < 1:
        raise SystemExit(f"invalid --cycles {text!r}")
    return sorted(out)


def fit_eps(cycles, P_L, fit_cycles):
    """eps_L from P_L(N) over fit_cycles, with the fit of decode_experiment.py."""
    P = np.array([P_L[list(cycles).index(N)] for N in fit_cycles])
    t_interp = np.linspace(1, max(cycles) + 1, 200)
    eps, eps_err, P_fit = de.fit_logical_error(P, np.array(fit_cycles, dtype=float), t_interp)
    return {"cycles_used": list(fit_cycles), "eps_L": float(eps), "eps_L_err": float(eps_err),
            "cycle_interp": t_interp.tolist(), "P_L_fit": np.asarray(P_fit).tolist()}


def result_path(model, basis, decoding):
    return os.path.join(RESULTS, f"logical_error_{model}_{basis}_{decoding}.json")


def load_full(basis, decoding):
    """The full model, decoded by Pauli_sim.py with the current priors."""
    path = os.path.join(FULL_RESULTS, f"logical_error_sim_{basis}_{decoding}.json")
    if not os.path.isfile(path):
        raise SystemExit(f"missing {path}: decode the full model first "
                         f"(cd ../Pauli_simulation && python Pauli_sim.py decode)")
    with open(path) as f:
        full = json.load(f)
    if full["noise"] != ec.NoiseParams().to_dict():
        raise SystemExit(f"{path} was decoded with noise {full['noise']}, not exp_circuit.NoiseParams() = "
                         f"{ec.NoiseParams().to_dict()}; regenerate and decode the full model (Pauli_sim.py)")
    return full


# run: sample and decode the models without one error type
def _precomputed_status(model, basis, decoding, cycles, ns, noise, relay, mip, out_dir):
    """Check whether a precomputed summary + completed checkpoints already match the requested settings.

    Returns 'same_stream' if checkpoints match this platform's Stim PRNG stream (or store obs_true),
    'other_stream' if checkpoints + summary are complete and valid for the exact settings/DEM on another
    platform/Stim version (where Stim's SIMD sampler PRNG stream differs), or None otherwise."""
    jpath = result_path(model, basis, decoding)
    if not os.path.isfile(jpath):
        return None
    with open(jpath) as f:
        saved = json.load(f)
    if (saved.get("model") != model or saved.get("basis") != basis or saved.get("decoding") != decoding
            or saved.get("cycles") != cycles or saved.get("seed") != ns.seed
            or saved.get("noise") != noise.to_dict() or saved.get("relay") != relay.to_dict()
            or saved.get("shots") != [ns.simulate] * len(cycles)
            or saved.get("mip", {}).get("enabled") != mip.enabled):
        return None
    other_stream = False
    for i, N in enumerate(cycles):
        ckpt = os.path.join(out_dir, f"N{N}_decoded.mat")
        if not os.path.isfile(ckpt):
            return None
        c = de.load_checkpoint(ckpt)
        h, h_exact = de.checkpoint_hashes(N, ns, noise, relay, mip)
        if c["num_shots"] != ns.simulate or int(c["done"]) != ns.simulate:
            return None
        if mip.enabled and np.any(~c["relay_converged"] & ~c["mip_attempted"]):
            return None
        if c["config_hash"] not in (h, h_exact):
            return None
        if (int(c["relay_converged"].sum()) != saved["relay_converged"][i]
                or int(c["mip_attempted"].sum()) != saved["mip_attempted"][i]
                or int(c["mip_success"].sum()) != saved["mip_success"][i]):
            return None
        dm = ec.build_dem(N, basis, noise, decoding)
        det, obs_true, _ = dm.dem.compile_sampler(seed=ns.seed + N).sample(ns.simulate)
        dh = de.data_hash(dm.dem, det.astype(np.uint8), obs_true.astype(np.uint8))
        if c["data_hash"] not in ("", dh) and "obs_true" not in c:
            other_stream = True
    return "other_stream" if other_stream else "same_stream"


def run(args):
    if args.threads > 0:       # relay_bp's thread pool reads this variable on first use
        os.environ["RAYON_NUM_THREADS"] = str(args.threads)
    models = parse_list(args.models, MODELS, "--models")
    bases = parse_list(args.basis, ["Z", "X"], "--basis")
    cycles = parse_cycles(args.cycles)
    relay = de.RelayConfig()   # the defaults of decode_experiment.py: the decoder of the experiment
    mip = de.MipConfig(enabled=not args.no_mip, time_limit=args.mip_time_limit, workers=max(1, args.workers))
    print(f"cores={os.cpu_count()} relay_threads={args.threads or 'all'} mip_workers={mip.workers} "
          f"chunk={args.chunk} shots={args.shots} cycles={cycles} models={models}\n"
          f"relay={relay.to_dict()}\nmip={mip.to_dict()}", flush=True)
    os.makedirs(RESULTS, exist_ok=True)
    for model in models:
        noise = model_noise(model)
        for basis in bases:
            tag = f"{model}_{basis}_{args.decoding}"
            out_dir = os.path.join(RESULTS, tag)
            os.makedirs(out_dir, exist_ok=True)
            ns = types.SimpleNamespace(basis=basis, decoding=args.decoding, simulate=args.shots, max_shots=0,
                                       seed=model_seed(args.seed, model, basis), chunk=args.chunk,
                                       syndrome_dir="", label="budget")
            print(f"\n[{tag}] noise={noise.to_dict()}", flush=True)
            if args.force:
                for N in cycles:
                    p = os.path.join(out_dir, f"N{N}_decoded.mat")
                    if os.path.isfile(p):
                        os.remove(p)
            else:
                st = _precomputed_status(model, basis, args.decoding, cycles, ns, noise, relay, mip, out_dir)
                if st == "other_stream":
                    with open(result_path(model, basis, args.decoding)) as f:
                        saved = json.load(f)
                    fit = saved.get("fit")
                    eps = f"{100 * fit['eps_L']:.3f} +- {100 * fit['eps_L_err']:.3f} %" if fit else "(no fit)"
                    print(f"[{tag}] precomputed checkpoints and summary up to date "
                          f"(Stim PRNG stream differs on this platform; pass --force to resample)  "
                          f"P_L = {np.round(saved['P_L'], 4).tolist()}  eps_L = {eps}", flush=True)
                    continue
            decoded = {N: de.decode_condition(N, ns, noise, relay, mip, out_dir) for N in cycles}
            res = de.summarize(cycles, decoded)
            fit = fit_eps(cycles, res["P_L"], [N for N in cycles if N >= 2]) if sum(N >= 2 for N in cycles) >= 3 else None
            removed = next(t for t, (m, _) in ERROR_TYPES.items() if m == model)
            out = {"model": model, "removed": removed, "basis": basis, "decoding": args.decoding,
                   "cycles": cycles, "seed": ns.seed, "noise": noise.to_dict(), "relay": relay.to_dict(),
                   "mip": mip.to_dict(), **res, "fit": fit}
            with open(result_path(model, basis, args.decoding), "w") as f:
                json.dump(out, f, indent=1)
            eps = f"{100 * fit['eps_L']:.3f} +- {100 * fit['eps_L_err']:.3f} %" if fit else "(no fit)"
            print(f"[{tag}] P_L = {np.round(res['P_L'], 4).tolist()}  eps_L = {eps}", flush=True)
    print(f"\nresults in {RESULTS}; next: python error_budget.py analyze", flush=True)


# analyze: budget
def budget(reduction):
    """Normalized contributions of the error types; a negative reduction (statistical noise) counts as 0."""
    r = {t: max(float(v), 0.0) for t, v in reduction.items()}
    total = sum(r.values())
    return {t: (v / total if total > 0 else float("nan")) for t, v in r.items()}


def logical_budget(basis, decoding, n_boot, rng):
    full = load_full(basis, decoding)
    fit_cycles = full["fit"]["cycles_used"]
    res = {"full": full}
    for model in MODELS:
        path = result_path(model, basis, decoding)
        if not os.path.isfile(path):
            print(f"{basis} basis: missing {os.path.relpath(path, HERE)}; run: python error_budget.py run", flush=True)
            return None
        with open(path) as f:
            res[model] = json.load(f)
        if not set(fit_cycles) <= set(res[model]["cycles"]):
            raise SystemExit(f"{path}: N = {res[model]['cycles']}, but the fit of the full model uses N = "
                             f"{fit_cycles}; run with --cycles covering them")
    names = ["full"] + MODELS
    fits = {m: fit_eps(res[m]["cycles"], res[m]["P_L"], fit_cycles) for m in names}
    assert abs(fits["full"]["eps_L"] - full["fit"]["eps_L"]) < 1e-9, "refit of the full model differs"
    eps = {m: fits[m]["eps_L"] for m in names}
    reduction = {t: eps["full"] - eps[tag] for t, (tag, _) in ERROR_TYPES.items()}

    # parametric bootstrap: P_L(N) ~ Binomial(shots, P_L) / shots for every model, refit, recompute
    t = np.array(fit_cycles, dtype=float)
    idx = {m: [res[m]["cycles"].index(N) for N in fit_cycles] for m in names}
    boot_frac = {k: [] for k in ERROR_TYPES}
    boot_red = {k: [] for k in ERROR_TYPES}
    boot_eps = {m: [] for m in names}
    for _ in range(n_boot):
        e = {}
        for m in names:
            n = np.array([res[m]["shots"][i] for i in idx[m]])
            P = rng.binomial(n, [res[m]["P_L"][i] for i in idx[m]]) / n
            e[m] = de.fit_logical_error(P, t, [1.0])[0]
            boot_eps[m].append(e[m])
        r = {k: e["full"] - e[tag] for k, (tag, _) in ERROR_TYPES.items()}
        for k, v in budget(r).items():
            boot_frac[k].append(v)
        for k, v in r.items():
            boot_red[k].append(v)
    return {
        "full_model": os.path.relpath(os.path.join(FULL_RESULTS, f"logical_error_sim_{basis}_{decoding}.json"), MEMORY),
        "fit_cycles": fit_cycles,
        "shots": {m: [res[m]["shots"][i] for i in idx[m]] for m in names},
        "P_L": {m: [res[m]["P_L"][i] for i in idx[m]] for m in names},
        "eps_L": eps,
        "eps_L_err": {m: fits[m]["eps_L_err"] for m in names},
        "reduction": reduction,
        "reduction_err": {k: float(np.std(v)) for k, v in boot_red.items()},
        "sum_of_reductions_over_eps_full": sum(reduction.values()) / eps["full"],
        "budget": budget(reduction),
        "budget_err": {k: float(np.nanstd(v)) for k, v in boot_frac.items()},
        "_boot_eps": {m: np.array(v) for m, v in boot_eps.items()},   # for the average; not saved
    }


def average_budget(per_basis):
    """Budget of eps_L averaged over the bases (the manuscript quotes the average of the Z and X bases): eps_L
    of every model is averaged over the bases, then reduced and normalized as for one basis. The errors
    pair the bootstrap samples of the two bases, which are independent."""
    bases = list(per_basis)
    names = ["full"] + MODELS
    eps = {m: float(np.mean([per_basis[b]["eps_L"][m] for b in bases])) for m in names}
    eps_err = {m: float(np.sqrt(sum(per_basis[b]["eps_L_err"][m] ** 2 for b in bases)) / len(bases)) for m in names}
    reduction = {t: eps["full"] - eps[tag] for t, (tag, _) in ERROR_TYPES.items()}
    boot = {m: np.mean([per_basis[b]["_boot_eps"][m] for b in bases], axis=0) for m in names}
    boot_red = {t: boot["full"] - boot[tag] for t, (tag, _) in ERROR_TYPES.items()}
    boot_frac = [budget({t: boot_red[t][i] for t in ERROR_TYPES}) for i in range(len(boot["full"]))]
    return {
        "bases": bases,
        "eps_L": eps,
        "eps_L_err": eps_err,
        "reduction": reduction,
        "reduction_err": {t: float(np.std(v)) for t, v in boot_red.items()},
        "sum_of_reductions_over_eps_full": sum(reduction.values()) / eps["full"],
        "budget": budget(reduction),
        "budget_err": {t: float(np.nanstd([f[t] for f in boot_frac])) for t in ERROR_TYPES},
    }


def detection_budget(N, shots, seed):
    """Mean detection probability of the bulk layers 2..N of the X- and Z-type checks (both bases pooled):
    full model from ../Pauli_simulation/Sim_data/syndrome, the models without one error type from DEM samples."""
    from scipy.io import loadmat
    p = {"X-type": {}, "Z-type": {}}
    acc = {"X-type": [], "Z-type": []}
    for basis in ("Z", "X"):                 # full model: the simulated data of Pauli_sim.py
        path = os.path.join(FULL_DATA, "syndrome", f"{N}cycle_{basis}_syndrome.mat")
        if not os.path.isfile(path):
            print(f"(detection budget skipped: missing {path})")
            return None
        syn = loadmat(path, variable_names=["syndrome"])["syndrome"]   # shots x (N+1) layers x 17 checks
        acc["X-type"].append(syn[:, 1:N, :8].mean())                  # X0..X5, X7, X8
        acc["Z-type"].append(syn[:, 1:N, 8:].mean())                  # Z0..Z8
    for key in p:
        p[key]["full"] = float(np.mean(acc[key]))
    for model in MODELS:
        acc = {"X-type": [], "Z-type": []}
        for basis in ("Z", "X"):
            dm = ec.build_dem(N, basis, model_noise(model), "XYZ")
            det = dm.dem.compile_sampler(seed=model_seed(seed, model, basis) + 77).sample(shots)[0]
            layout = ec.detector_layout(N, basis, "XYZ")
            for kind in ("X", "Z"):
                cols = [k for k, (layer, name) in enumerate(layout) if 2 <= layer <= N and name[0] == kind]
                acc[f"{kind}-type"].append(det[:, cols].mean())
        for key in p:
            p[key][model] = float(np.mean(acc[key]))
    return {"N": N, "layers": f"2..{N}", "full_model": os.path.relpath(os.path.join(FULL_DATA, "syndrome"), MEMORY),
            "shots_per_basis_without": shots, "detection_probability": p,
            "budget": {key: budget({t: p[key]["full"] - p[key][tag] for t, (tag, _) in ERROR_TYPES.items()})
                       for key in p}}


def spread(ys, d, lo=0.0, hi=1.0):
    """Label positions next to ys (ascending), at least d apart and within [lo, hi]."""
    out = []
    for y in ys:
        out.append(max(y, out[-1] + d) if out else max(y, lo))
    for i in range(len(out) - 1, -1, -1):
        out[i] = min(out[i], hi if i == len(out) - 1 else out[i + 1] - d)
    return out


def plot(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font = os.path.join(REPO, "Arial.ttf")
    if os.path.isfile(font):
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"] = "Arial"
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    bases = [b for b in ("Z", "X") if b in result["logical"]]
    names = ["full"] + MODELS
    labels = {"full": "full", **{tag: f"no {t}" for t, (tag, _) in ERROR_TYPES.items()}}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.0, 3.0), gridspec_kw={"width_ratios": [2.4, 1]})
    # a: eps_L of every model
    x = np.arange(len(names))
    top = 0.0
    for j, b in enumerate(bases):
        r = result["logical"][b]
        y, err = [100 * r["eps_L"][m] for m in names], [100 * r["eps_L_err"][m] for m in names]
        top = max(top, max(np.add(y, err)))
        ax1.bar(x + (j - 0.5 * (len(bases) - 1)) * 0.38, y, 0.36, yerr=err, color=("#3d9a5c", "#c0504d")[j],
                label=f"{b} basis", error_kw={"elinewidth": 0.7, "capsize": 1.5})
    ax1.set_ylim(0, 1.4 * top)                 # room for the legend above the bars
    ax1.set_xticks(x)
    ax1.set_xticklabels([labels[m] for m in names], rotation=35, ha="right")
    ax1.set_ylabel(r"$\varepsilon_L$ per logical qubit per cycle (%)")
    ax1.legend(frameon=False, loc="upper right", ncol=2)
    ax1.set_title("a  simulated $\\varepsilon_L$", loc="left", fontsize=8)
    # b: budget of eps_L averaged over the bases (one basis if only one was analyzed) as one stacked column;
    #    names inside, or to the right where a segment is thin
    avg = result.get("average")
    src = avg["budget"] if avg else result["logical"][bases[0]]["budget"]
    frac = {t: src[t] for t in FIGURE_TYPES}
    lo, thin = 0.0, []
    for t, v in frac.items():
        ax2.bar(0, v, bottom=lo, width=0.7, color=COLORS[t], edgecolor="white", linewidth=0.8)  # white gaps
        if v >= 0.06:
            ax2.text(0, lo + v / 2, SHORT[t], ha="center", va="center",
                     color="white" if t in ("CZ", "DD") else "black")
        elif v > 0:
            thin.append((t, lo + v / 2))
        lo += v
    for (t, y), yl in zip(thin, spread([y for _, y in thin], 0.05)):
        ax2.plot([0.37, 0.47], [y, yl], color="0.4", lw=0.6, clip_on=False)
        ax2.text(0.5, yl, SHORT[t], ha="left", va="center")
    ax2.set_xlim(-0.6, 1.0)
    ax2.set_ylim(0, 1)
    ax2.set_xticks([0])
    ax2.set_xticklabels([" and ".join(avg["bases"]) + " average" if avg else f"{bases[0]} basis"])
    ax2.tick_params(axis="x", length=0)
    ax2.set_ylabel("logical error budget")
    ax2.set_title("b  logical error budget", loc="left", fontsize=8)
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def report(title, r):
    print(f"\n{title}")
    print("  eps_L (%)        " + "  ".join(f"{m} {100 * r['eps_L'][m]:.3f}({100 * r['eps_L_err'][m]:.3f})"
                                          for m in ["full"] + MODELS))
    print("  reduction (%)    " + "  ".join(f"{t} {100 * v:.3f}({100 * r['reduction_err'][t]:.3f})"
                                          for t, v in r["reduction"].items())
          + f"   sum / eps_full = {r['sum_of_reductions_over_eps_full']:.2f}")
    print("  budget (%)       " + "  ".join(f"{t} {100 * v:.1f}+-{100 * r['budget_err'][t]:.1f}"
                                          for t, v in r["budget"].items()))


def analyze(args):
    rng = np.random.default_rng(args.seed)
    result = {
        "method": "remove one error type from exp_circuit.NoiseParams(), resimulate and decode with matched "
                  "priors; contribution = eps_L(full) - eps_L(without the type), normalized over the types "
                  "(negative values count as 0). Full model: Pauli_simulation/Sim_results. 'average': eps_L "
                  "of every model averaged over the Z and X bases, then reduced and normalized (the budget of "
                  "the figures).",
        "decoding": args.decoding,
        "noise_full": ec.NoiseParams().to_dict(),
        "error_types": {t: {"model": tag, "zeroed": list(fields)} for t, (tag, fields) in ERROR_TYPES.items()},
        "bootstrap": args.bootstrap,
        "logical": {},
    }
    for basis in parse_list(args.basis, ["Z", "X"], "--basis"):
        r = logical_budget(basis, args.decoding, args.bootstrap, rng)
        if r is None:
            continue
        result["logical"][basis] = r
        report(f"{basis} basis, fit over N = {r['fit_cycles']}", r)
    if len(result["logical"]) == 2:
        result["average"] = average_budget(result["logical"])
        report("average of the Z and X bases (eps_L of every model averaged, then reduced and normalized)",
               result["average"])
    elif result["logical"]:
        print("(no average: it needs both bases)")
    for r in result["logical"].values():
        r.pop("_boot_eps")
    if not args.no_detection:
        det = detection_budget(args.detection_n, args.detection_shots, args.seed)
        if det:
            result["detection"] = det
            for key, b in det["budget"].items():
                print(f"detection budget, {key} (%, layers {det['layers']}): "
                      + "  ".join(f"{t} {100 * v:.1f}" for t, v in b.items()))
    out = os.path.join(HERE, f"error_budget_{args.decoding}.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    print(f"saved {out}")
    if result["logical"] and not args.no_plot:
        try:
            fig = os.path.join(HERE, f"fig_error_budget_{args.decoding}.pdf")
            plot(result, fig)
            print(f"saved {fig}")
        except Exception as exc:            # the figure is optional (e.g. no matplotlib)
            print(f"(plot skipped: {exc})")


def main(argv=None):
    check_error_types()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    r = sub.add_parser("run", help="sample and decode the models without one error type -> Budget_results/")
    r.add_argument("--models", default="all", help=f"all or comma-separated of {', '.join(MODELS)}")
    r.add_argument("--basis", default="Z,X")
    r.add_argument("--cycles", default="2-6", help="N of the simulations (must cover the fit of the full model)")
    r.add_argument("--shots", type=int, default=10000, help="shots per model, basis and N")
    r.add_argument("--decoding", default="XYZ", choices=["XYZ", "XZ"])
    r.add_argument("--seed", type=int, default=20261110)
    r.add_argument("--chunk", type=int, default=1000, help="shots per Relay-BP batch and per checkpoint")
    r.add_argument("--threads", type=int, default=0, help="Relay-BP threads (0 = all cores)")
    r.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="processes for the MIP fallback")
    r.add_argument("--mip-time-limit", type=float, default=de.DEFAULT_MIP_TIME_LIMIT,
                   help="seconds per MIP solve (default 300); at the limit the best feasible solution found is "
                        "used; 0 = no limit")
    r.add_argument("--no-mip", action="store_true", help="Relay-BP only")
    r.add_argument("--force", action="store_true",
                   help="discard existing checkpoints for the selected models/bases and resample")
    a = sub.add_parser("analyze", help="budget -> error_budget_{decoding}.json and fig_error_budget_{decoding}.pdf")
    a.add_argument("--basis", default="Z,X")
    a.add_argument("--decoding", default="XYZ", choices=["XYZ", "XZ"])
    a.add_argument("--bootstrap", type=int, default=2000, help="bootstrap samples for the errors")
    a.add_argument("--detection-n", type=int, default=6, help="N of the detection budget")
    a.add_argument("--detection-shots", type=int, default=100000, help="DEM samples per model and basis")
    a.add_argument("--no-detection", action="store_true")
    a.add_argument("--no-plot", action="store_true")
    a.add_argument("--seed", type=int, default=20261110)
    args = ap.parse_args(argv)
    (run if args.step == "run" else analyze)(args)


if __name__ == "__main__":
    main()
