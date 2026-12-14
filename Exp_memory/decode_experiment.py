"""Decode the experimental syndromes of the [[18,4,4]] BB-code memory experiment
(X6 removed) and extract the logical error per logical qubit per cycle.

For every number of rounds N:
  1. load Exp_data/syndrome/{N}cycle_{basis}_syndrome.mat (detectors, logical_flip);
  2. build the circuit-level DEM of the experimental circuit (exp_circuit.py);
  3. decode all shots with Relay-BP in parallel batches (--chunk shots per
     batch, all cores or --threads), checkpointing after every batch;
  4. send the shots on which Relay-BP did not converge to the exact MIP decoder
     in a pool of --workers processes (deferred MIP fallback), see
     cascade_decoder.py; at most --mip-time-limit (default 300 s) per shot, after
     which the best feasible solution found is used (counted in mip_timeout);
  5. a shot is a logical error if any of the 4 predicted logical flips differs
     from the measured logical_flip -> P_L(N) (4-logical-qubit block error).
Then
  6. P_L(N) is fitted with fit_logical_error() from
     ../LG_BB_codes.py (least squares on log[1 - P_L(t)]); that
     function converts the per-cycle block error to the error per logical qubit
     per cycle with k_to_one(., 4). The per-logical-qubit points
     k_to_one(P_L(N), 4) are saved as well.
  7. results are written to Exp_results/ and plotted (plot_logical_error.py).

Checkpoints (Exp_results/{tag}/N{N}_decoded.mat) let an interrupted run resume and
let finished N be skipped; they store hashes of the settings and of the detector
error model and data, and refuse to resume if any of them changed. A checkpoint in
which no MIP solve stopped at the time limit (all MIP solutions proven optimal)
remains valid for any time limit.

Usage:
    python decode_experiment.py                         # Z basis, XYZ decoding, N = 1..6
    python decode_experiment.py --workers 100 --chunk 5000   # many-core server
    python decode_experiment.py --decoding XZ
    python decode_experiment.py --fit-cycles 1,2,3,4,5,6   # N used in the fit (default: N >= 2)
    python decode_experiment.py --simulate 2000         # Pauli simulation from the same DEM
    python decode_experiment.py --cycles 1,2,3 --max-shots 200   # quick test
    python decode_experiment.py --syndrome-dir Pauli_simulation/Sim_data/syndrome \
        --results-dir Pauli_simulation/Sim_results --label sim   # simulated raw data (Pauli_sim.py)
"""

import argparse
import dataclasses
import hashlib
import json
import os
import sys
import time

import numpy as np
from scipy.io import loadmat, savemat

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]        # this folder first: its own exp_circuit, cascade_decoder

import exp_circuit as ec
from cascade_decoder import (CascadeDecoder, DEFAULT_MIP_TIME_LIMIT, MipConfig, RelayConfig,
                             TIME_LIMIT_STATUSES)
from LG_BB_codes import fit_logical_error, k_to_one

NUM_LOGICAL = ec.NUM_LOGICAL


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--basis", default="Z", choices=["Z", "X"])
    ap.add_argument("--decoding", default="XYZ", choices=["XYZ", "XZ"],
                    help="XYZ: all detectors (X/Z correlations); XZ: same-basis detectors only")
    ap.add_argument("--cycles", default="1,2,3,4,5,6", help="comma-separated list of N")
    ap.add_argument("--fit-cycles", default="",
                    help="comma-separated N used in the fit (default: all of --cycles except N = 1; "
                         "at least 3 values)")
    ap.add_argument("--syndrome-dir", default=os.path.join(HERE, "Exp_data", "syndrome"),
                    help="folder with {N}cycle_{basis}_syndrome.mat (default: Exp_data/syndrome)")
    ap.add_argument("--results-dir", default=os.path.join(HERE, "Exp_results"))
    ap.add_argument("--label", default="exp",
                    help="name of the data of --syndrome-dir in the tag {label}_{basis}_{decoding} (default: exp, "
                         "the experiment; Pauli_simulation/Pauli_sim.py decode uses sim)")
    ap.add_argument("--max-shots", type=int, default=0, help="decode only the first shots (testing)")
    ap.add_argument("--simulate", type=int, default=0,
                    help="instead of the experiment, decode this many shots sampled from the DEM")
    ap.add_argument("--seed", type=int, default=20261007)
    ap.add_argument("--chunk", type=int, default=1000,
                    help="shots per parallel Relay-BP batch (and per checkpoint); use several x the core count")
    ap.add_argument("--threads", type=int, default=0,
                    help="Relay-BP threads (sets RAYON_NUM_THREADS); 0 = all cores")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                    help="processes for the MIP fallback (default: all cores)")
    ap.add_argument("--mip-time-limit", type=float, default=DEFAULT_MIP_TIME_LIMIT,
                    help="seconds per MIP solve (default 300); at the limit the best feasible solution found is "
                         "used; 0 = no limit")
    ap.add_argument("--no-mip", action="store_true", help="Relay-BP only")
    ap.add_argument("--no-plot", action="store_true")
    for name, val in RelayConfig().to_dict().items():
        ap.add_argument("--relay-" + name.replace("_", "-"), type=type(val), default=val)
    return ap.parse_args()


def load_experiment(syndrome_dir, N, basis, decoding):
    d = loadmat(os.path.join(syndrome_dir, f"{N}cycle_{basis}_syndrome.mat"))
    assert int(d["cycle_num"].ravel()[0]) == N and str(np.ravel(d["basis"])[0]) == basis
    det = ec.select_detectors(d["detectors"], N, basis, decoding).astype(np.uint8)
    return det, d["logical_flip"].astype(np.uint8)


def config_hash(N, args, noise, relay, mip):
    """Hash of every setting that changes the decoded results of one N."""
    cfg = {"N": N, "basis": args.basis, "decoding": args.decoding, "max_shots": args.max_shots,
           "source": (["sim", args.simulate, args.seed] if args.simulate
                      else "exp" if args.label == "exp" else ["data", args.label]),
           "noise": noise.to_dict(), "relay": relay.to_dict(),
           "mip": {"enabled": mip.enabled, "time_limit": mip.time_limit}}
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def checkpoint_hashes(N, args, noise, relay, mip):
    """(hash of the settings, hash of the same settings without an MIP time limit). A checkpoint carries the
    second one as long as none of its MIP solves stopped at the time limit (its MIP solutions are then proven
    optimal), so it is valid for any time limit; afterwards it carries the first one."""
    return (config_hash(N, args, noise, relay, mip),
            config_hash(N, args, noise, relay, dataclasses.replace(mip, time_limit=0.0)))


def dem_hash(dem):
    """Hash of the detector error model."""
    return hashlib.sha1(str(dem).encode()).hexdigest()[:16]


def data_hash(dem, det, obs):
    """Hash of the detector error model and of the decoded data (detectors, logical flips)."""
    h = hashlib.sha1(str(dem).encode())
    for a in (det, obs):
        h.update(str(a.shape).encode() + np.ascontiguousarray(a, dtype=np.uint8).tobytes())
    return h.hexdigest()[:16]


# Per-N checkpoint (Exp_results/{tag}/N{N}_decoded.mat), readable in MATLAB:
#   num_shots, done (shots decoded by Relay-BP so far), pred (shots x 4 predicted logical flips),
#   relay_converged, mip_attempted, mip_success, mip_timeout (MIP solve stopped at the time limit),
#   relay_iterations (shots x 1), relay_seconds, mip_seconds, config_hash (settings),
#   data_hash (DEM and data), dem_hash (DEM).
def save_checkpoint(path, c):
    tmp = path[:-len(".mat")] + ".tmp.mat"
    savemat(tmp, c, do_compression=True, oned_as="column")
    os.replace(tmp, path)


def load_checkpoint(path):
    d = loadmat(path)
    scalar = lambda k: np.ravel(d[k])[0]
    n = int(scalar("num_shots"))
    out = {"num_shots": n, "done": int(scalar("done")),
           "pred": d["pred"].astype(np.uint8).reshape(-1, NUM_LOGICAL),
           "relay_converged": d["relay_converged"].ravel().astype(bool),
           "mip_attempted": d["mip_attempted"].ravel().astype(bool),
           "mip_success": d["mip_success"].ravel().astype(bool),
           "mip_timeout": (d["mip_timeout"].ravel().astype(bool) if "mip_timeout" in d else np.zeros(n, bool)),
           "relay_iterations": d["relay_iterations"].ravel().astype(np.int64),
           "relay_seconds": float(scalar("relay_seconds")), "mip_seconds": float(scalar("mip_seconds")),
           "config_hash": str(scalar("config_hash")) if "config_hash" in d else "",
           "data_hash": str(scalar("data_hash")) if "data_hash" in d else "",
           "dem_hash": str(scalar("dem_hash")) if "dem_hash" in d else ""}
    if "obs_true" in d:
        out["obs_true"] = d["obs_true"].astype(np.uint8).reshape(-1, NUM_LOGICAL)
    return out


def decode_condition(N, args, noise, relay, mip, out_dir):
    """Decode one N (Relay-BP in checkpointed batches, then deferred MIP); returns the per-shot arrays."""
    dm = ec.build_dem(N, args.basis, noise, args.decoding)
    if args.simulate:
        sampler = dm.dem.compile_sampler(seed=args.seed + N)
        det, obs_true, _ = sampler.sample(args.simulate)
        det, obs_true = det.astype(np.uint8), obs_true.astype(np.uint8)
    else:
        det, obs_true = load_experiment(args.syndrome_dir, N, args.basis, args.decoding)
    if args.max_shots:
        det, obs_true = det[:args.max_shots], obs_true[:args.max_shots]
    n = det.shape[0]
    assert det.shape[1] == dm.dem.num_detectors and obs_true.shape[1] == dm.dem.num_observables

    ckpt = os.path.join(out_dir, f"N{N}_decoded.mat")
    (h, h_exact), dh, dm_h = checkpoint_hashes(N, args, noise, relay, mip), data_hash(dm.dem, det, obs_true), dem_hash(dm.dem)
    if os.path.exists(ckpt):
        c = load_checkpoint(ckpt)
        if c["num_shots"] != n:
            raise SystemExit(f"{ckpt} was made with a different number of shots; delete it to restart")
        if c["config_hash"] not in (h, h_exact):
            raise SystemExit(f"{ckpt} was decoded with different settings (noise, Relay-BP, MIP, seed or "
                             f"shots); delete {out_dir} or use another --results-dir")
        if c["data_hash"] not in ("", dh):
            # Reuse stored obs_true from a completed --simulate checkpoint if platform PRNG streams differ
            complete = (int(c["done"]) == n
                        and not (mip.enabled and np.any(~c["relay_converged"] & ~c["mip_attempted"])))
            if args.simulate and complete and "obs_true" in c and c.get("dem_hash") in ("", dm_h):
                obs_true = c["obs_true"]
            else:
                hint = (" (Stim's DEM sampler PRNG stream differs across platforms/versions)"
                        if args.simulate else "")
                raise SystemExit(f"{ckpt} was decoded with another circuit or other data{hint}; "
                                 f"delete {out_dir} or use another --results-dir")
        else:
            c["data_hash"] = dh
    else:
        c = dict(num_shots=n, done=0, pred=np.zeros((n, NUM_LOGICAL), np.uint8),
                 relay_converged=np.zeros(n, bool), mip_attempted=np.zeros(n, bool),
                 mip_success=np.zeros(n, bool), mip_timeout=np.zeros(n, bool),
                 relay_iterations=np.zeros(n, np.int64),
                 relay_seconds=0.0, mip_seconds=0.0, config_hash=h_exact, data_hash=dh, dem_hash=dm_h)
        if args.simulate:
            c["obs_true"] = obs_true

    decoder = CascadeDecoder(dm.check_matrix, dm.observables_matrix, dm.error_priors, relay, mip)
    done, t_start = int(c["done"]), time.time()
    session_start = done
    print(f"N={N}: {n} shots, {dm.dem.num_detectors} detectors, {dm.check_matrix.shape[1]} error "
          f"mechanisms; Relay-BP resumes at shot {done}", flush=True)

    # Stage 1: Relay-BP on all shots, in parallel batches
    while done < n:
        stop = min(done + args.chunk, n)
        obs, conv, iters, secs = decoder.relay_stage(det[done:stop])
        sl = slice(done, stop)
        c["pred"][sl], c["relay_converged"][sl], c["relay_iterations"][sl] = obs, conv, iters
        c["relay_seconds"] = float(c["relay_seconds"]) + secs
        c["done"] = done = stop
        save_checkpoint(ckpt, c)
        rate = (time.time() - t_start) / max(stop - session_start, 1)
        fails = np.any(c["pred"][:stop] != obs_true[:stop], axis=1).mean()
        print(f"  N={N} Relay-BP {stop}/{n}  P_L so far={fails:.4f}  non-converged="
              f"{int((~c['relay_converged'][:stop]).sum())}  ({rate * 1e3:.1f} ms/shot wall)", flush=True)

    # Stage 2: deferred MIP for the non-converged shots not yet attempted
    todo = np.flatnonzero(~c["relay_converged"] & ~c["mip_attempted"]) if mip.enabled else []
    if len(todo):
        print(f"  N={N} MIP fallback: {len(todo)} shots, {min(mip.workers, len(todo))} workers", flush=True)
        t1 = time.time()
        for k, (i, o, st, _) in enumerate(decoder.mip_stage(det, todo), 1):
            c["mip_attempted"][i] = True
            if st in TIME_LIMIT_STATUSES:  # stopped at the time limit: no longer valid without a limit
                c["mip_timeout"][i] = True
                c["config_hash"] = h
            if o is not None:            # keep the Relay-BP guess if the MIP failed
                c["pred"][i] = o
                c["mip_success"][i] = True
            else:
                print(f"    shot {i}: MIP failed ({st}); Relay-BP prediction kept", flush=True)
            if k % 50 == 0:
                save_checkpoint(ckpt, c)
        c["mip_seconds"] = float(c["mip_seconds"]) + (time.time() - t1)
        save_checkpoint(ckpt, c)
        nt = int(c["mip_timeout"][todo].sum())
        nf = int((c["mip_timeout"][todo] & ~c["mip_success"][todo]).sum())   # no feasible solution in time
        note = (f"; {nt} stopped at the time limit of {mip.time_limit:g} s ("
                + (f"{nt - nf} with the best feasible solution, {nf} without one: Relay-BP guess kept)" if nf
                   else "best feasible solution used)")) if nt else ""
        print(f"  N={N} MIP done: solved {int(c['mip_success'][todo].sum())}/{len(todo)} in {time.time() - t1:.1f}s"
              + note, flush=True)
    c["obs_true"] = obs_true
    return c


def summarize(cycles, decoded):
    out = {k: [] for k in ["shots", "failures", "P_L", "P_L_err", "P_L_per_qubit", "P_L_per_qubit_err",
                           "per_observable_error", "relay_converged", "mip_attempted", "mip_success",
                           "mip_timeout", "relay_seconds", "mip_seconds"]}
    for N in cycles:
        c = decoded[N]
        wrong = c["pred"] != c["obs_true"]
        n = wrong.shape[0]
        fail = int(np.any(wrong, axis=1).sum())
        P = fail / n
        sP = np.sqrt(P * (1 - P) / n)
        out["shots"].append(n)
        out["failures"].append(fail)
        out["P_L"].append(P)
        out["P_L_err"].append(sP)
        out["P_L_per_qubit"].append(float(k_to_one(P, NUM_LOGICAL)))
        out["P_L_per_qubit_err"].append(float(sP / (NUM_LOGICAL * (1 - P) ** (1 - 1 / NUM_LOGICAL))))
        out["per_observable_error"].append(wrong.mean(axis=0).tolist())
        out["relay_converged"].append(int(c["relay_converged"].sum()))
        out["mip_attempted"].append(int(c["mip_attempted"].sum()))
        out["mip_success"].append(int(c["mip_success"].sum()))
        out["mip_timeout"].append(int(c["mip_timeout"].sum()))
        out["relay_seconds"].append(float(c["relay_seconds"]))
        out["mip_seconds"].append(float(c["mip_seconds"]))
    return out


def main():
    args = parse_args()
    if args.threads > 0:   # relay_bp's thread pool is created on first use and reads this variable
        os.environ["RAYON_NUM_THREADS"] = str(args.threads)
    cycles = [int(x) for x in args.cycles.split(",")]
    noise = ec.NoiseParams()
    relay = RelayConfig(**{k: getattr(args, "relay_" + k) for k in RelayConfig().to_dict()})
    mip = MipConfig(enabled=not args.no_mip, time_limit=args.mip_time_limit, workers=max(1, args.workers))
    if not args.label.isalnum():
        raise SystemExit("--label: letters and digits only")
    source = f"sim{args.simulate}" if args.simulate else args.label
    tag = f"{source}_{args.basis}_{args.decoding}" + (f"_first{args.max_shots}" if args.max_shots else "")
    out_dir = os.path.join(args.results_dir, tag)
    os.makedirs(out_dir, exist_ok=True)
    print(f"[{tag}] cores={os.cpu_count()} relay_threads={args.threads or 'all'} mip_workers={mip.workers} "
          f"chunk={args.chunk}\nnoise={noise.to_dict()}\nrelay={relay.to_dict()}\nmip={mip.to_dict()}",
          flush=True)

    decoded = {N: decode_condition(N, args, noise, relay, mip, out_dir) for N in cycles}
    res = summarize(cycles, decoded)

    # fit of the block error P_L (not P_L_per_qubit), step 6 of the docstring; default without N = 1
    if args.fit_cycles:
        fit_cycles = [int(x) for x in args.fit_cycles.split(",")]
    else:
        fit_cycles = [N for N in cycles if N >= 2]
    missing = sorted(set(fit_cycles) - set(cycles))
    if missing:
        raise SystemExit(f"--fit-cycles {missing} not in --cycles")
    fit = None
    if len(fit_cycles) >= 3:
        P_fit_in = np.array([res["P_L"][cycles.index(N)] for N in fit_cycles])
        t_interp = np.linspace(1, max(cycles) + 1, 200)           # fitted curve, drawn from N = 1
        eps, eps_err, P_fit = fit_logical_error(P_fit_in, np.array(fit_cycles, dtype=float), t_interp)
        fit = {"cycles_used": fit_cycles, "eps_L": float(eps), "eps_L_err": float(eps_err),
               "cycle_interp": t_interp.tolist(), "P_L_fit": np.asarray(P_fit).tolist(),
               "P_L_per_qubit_fit": k_to_one(np.asarray(P_fit), NUM_LOGICAL).tolist()}
    res_json = {
        "source": ("Pauli simulation" if args.simulate else "experiment" if args.label == "exp"
                   else f"{args.label}: {os.path.relpath(args.syndrome_dir, HERE)}"),
        "basis": args.basis, "decoding": args.decoding, "cycles": cycles,
        "noise": noise.to_dict(), "relay": relay.to_dict(), "mip": mip.to_dict(),
        **res,
        "fit": fit,
    }
    json_path = os.path.join(args.results_dir, f"logical_error_{tag}.json")
    with open(json_path, "w") as f:
        json.dump(res_json, f, indent=1)
    mat = {k: np.asarray(v) for k, v in res_json.items() if k not in ("noise", "relay", "mip", "fit")}
    if fit:
        mat.update({k: np.asarray(v) for k, v in fit.items()})
    savemat(json_path.replace(".json", ".mat"), mat)

    print()
    if fit:
        print(f"[{tag}] logical error per logical qubit per cycle (fit over N={fit_cycles}) = "
              f"{100 * fit['eps_L']:.2f} +- {100 * fit['eps_L_err']:.2f} %")
    else:
        print(f"[{tag}] fit skipped: needs at least 3 values of N (got {fit_cycles})")
    for i, N in enumerate(cycles):
        print(f"  N={N}: shots={res['shots'][i]:6d}  P_L={res['P_L'][i]:.4f}+-{res['P_L_err'][i]:.4f}  "
              f"per qubit={res['P_L_per_qubit'][i]:.4f}  relay non-converged="
              f"{res['shots'][i] - res['relay_converged'][i]}  MIP solved={res['mip_success'][i]}"
              + (f" (time limit reached: {res['mip_timeout'][i]})" if res["mip_timeout"][i] else ""))
    print(f"saved {json_path}")

    if not args.no_plot and not args.simulate and args.label == "exp":   # others: plot_logical_error.py --sim-json
        try:
            from plot_logical_error import plot_from_results
            plot_from_results(args.results_dir, args.basis, args.decoding, exp_json=json_path, sim_json=False,
                              out_stem=os.path.join(args.results_dir, f"fig_logical_error_{tag.removeprefix('exp_')}"))
        except ImportError as exc:
            print(f"(plot skipped: {exc})")


if __name__ == "__main__":
    main()
