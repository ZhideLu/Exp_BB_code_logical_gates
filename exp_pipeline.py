"""Data handling and decoding shared by the gate experiments (Exp_transversal, Exp_reference,
Exp_automorphism, Exp_fold, Exp_GHZ_Bell). The steps mirror Exp_memory:

  raw data          Exp_data/{name}.mat (or {name}_*.mat, concatenated)
                    initial_state  (shots x 18, product-state inputs only)
                    check_readouts (shots x 17 R, rounds 1..R, checks X0..X5 X7 X8 Z0..Z8)
                    final_state    (shots x 18, L0..L8 R0..R8)
  preprocessed      Exp_data/syndrome/{name}_syndrome.mat      (preprocess / save_preprocessed)
                    detectors, logical_flip, logical_readout, input_bits, ...
  decoded           <results>/{tag}/{name}_decoded.mat         (decode_dataset)
                    pred, relay_converged, mip_attempted, mip_success, ...

Detection events and logical flips are computed with the measurements-to-detections converter
of the circuit itself (LG_BB_codes.raw_to_detectors), so they always match the detector error
model used by the decoder. Decoding (--decoder): "ml" is an exact maximum-likelihood lookup table
for small DEMs (at most ML_MAX_BITS = 22 detectors + observables); "relay" is Relay-BP on all shots
in parallel batches, then the exact MIP decoder for the shots on which Relay-BP did not converge
(bb_cascade_decoder.py, the same decoder as Exp_memory; at most --mip-time-limit, default 300 s, per
shot, after which the best feasible solution found is used); "auto" takes "ml" whenever the DEM is
small enough, i.e. for the single-round experiments (Exp_reference, Exp_automorphism, Exp_fold,
Exp_GHZ_Bell). Exp_transversal
uses "relay" for all datasets. Simulated raw data in the same format come from the noisy circuit
(LG_BB_codes.sample_raw).

Every cache is checked against what it was made from: a preprocessed file is redone when the raw
files (names, sizes, contents) or the circuit change; a decoding checkpoint is used only with the
same decoder settings, detector error model and detector data (otherwise the run stops and asks
to delete it; one in which no MIP solve stopped at the time limit is valid for any limit);
simulated raw data are sampled again when the number of shots, the seed or the
circuit change; summary entries decoded with another circuit are dropped (update_summary).
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import time

import numpy as np
from scipy.io import loadmat, savemat, whosmat

import LG_BB_codes as lg
from bb_cascade_decoder import CascadeDecoder, DEFAULT_MIP_TIME_LIMIT, MipConfig, RelayConfig, TIME_LIMIT_STATUSES

RAW_KEYS = ("initial_state", "check_readouts", "final_state")
ML_MAX_BITS = 22   # exact ML lookup table up to 22 detectors + observables (memory ~ 50 bytes x 2^bits: 0.2 GB)


def _sha1(*parts):
    h = hashlib.sha1()
    for p in parts:
        h.update(p if isinstance(p, bytes) else str(p).encode())
    return h.hexdigest()[:16]


def circuit_digest(exp: lg.ExperimentCircuit):
    """Digest of the circuit of an experiment (operations, noise, detectors, observables)."""
    return _sha1(exp.circuit)


# Raw data
def find_raw_files(raw_dir, name):
    """Raw data of one dataset in raw_dir: {name}.mat, or its parts {name}_*.mat (e.g. one file per
    input state), sorted. Both forms at once are refused: a merged file kept next to its parts
    would count the shots twice."""
    merged = os.path.join(raw_dir, name + ".mat")
    parts = sorted(glob.glob(os.path.join(glob.escape(raw_dir), glob.escape(name) + "_*.mat")))
    if os.path.isfile(merged):
        if parts:
            raise SystemExit(f"{name}: {raw_dir} has both {name}.mat and {len(parts)} files {name}_*.mat "
                             f"({os.path.basename(parts[0])}, ...); keep either the merged file or its parts")
        return [merged]
    return parts


def load_raw(files):
    """Load and concatenate raw data files; returns a dict with the three arrays (uint8). An
    initial_state that only some of the files have is ignored."""
    parts = [loadmat(f) for f in files]
    out = {}
    for key in RAW_KEYS:
        arrs = [np.asarray(p[key]) for p in parts if key in p]
        if arrs and len(arrs) != len(parts):
            if key != "initial_state":
                raise ValueError(f"{key} is missing in some of {files}")
            print(f"warning: initial_state is missing in some of {[os.path.basename(f) for f in files]}; "
                  f"it is ignored", flush=True)
            arrs = []
        out[key] = np.concatenate(arrs, axis=0).astype(np.uint8) if arrs else None
    return out


def save_raw(path, raw, **extra):
    savemat(path, dict({k: raw[k] for k in RAW_KEYS if raw.get(k) is not None}, **extra), do_compression=True)


def _sim_signature(path):
    """sim_signature stored in a simulated raw data file (None if absent)."""
    if not os.path.exists(path) or "sim_signature" not in {v[0] for v in whosmat(path)}:
        return None
    return str(np.ravel(loadmat(path, variable_names=["sim_signature"])["sim_signature"])[0])


# Preprocessing
def preprocess(exp: lg.ExperimentCircuit, raw):
    """Raw readouts -> detection events, logical flips and bookkeeping (one dataset)."""
    if exp.num_init and raw.get("initial_state") is None:
        if exp.meta.get("experiment") in ("rb", "m_memory", "memory"):
            # fixed input (Methods: Benchmarking of transversal logical gates): without initial_state, assume input bit 0 on every data qubit
            print(f"{exp.name}: no initial_state in the raw data; assuming bit 0 on all data qubits "
                  f"(|0>, or |+> for X-basis preparation)", flush=True)
            raw = dict(raw, initial_state=np.zeros((np.asarray(raw["final_state"]).shape[0], lg.N_DATA), np.uint8))
        else:
            raise ValueError(f"{exp.name}: initial_state (the prepared product state of every shot) is required")
    det, obs = lg.raw_to_detectors(exp, raw["check_readouts"], raw["final_state"], raw.get("initial_state"))
    fin = np.asarray(raw["final_state"], dtype=np.int64)
    readout = np.stack([fin[:, s].sum(axis=1) % 2 for s in exp.observable_supports], axis=1).astype(np.uint8)
    out = {
        "name": exp.name,
        "detectors": det,
        "logical_flip": obs,                      # measured value xor value expected from the input
        "logical_readout": readout,               # raw parity of the final readout on each observable
        "logical_expected": readout ^ obs,        # value expected from the input (noiseless circuit)
        "observable_names": np.array(exp.observables, dtype=object),
        "observable_supports": np.array([" ".join(lg.DATA_NAMES[q] for q in s) for s in exp.observable_supports],
                                        dtype=object),
        "detector_layer": np.array([d[0] for d in exp.detector_info], dtype=np.int64),
        "detector_check": np.array([d[1] for d in exp.detector_info], dtype=object),
        "num_rounds": exp.num_rounds,
        "readout_basis": exp.readout_basis,
    }
    if exp.input_basis is not None:
        out["input_basis"] = exp.input_basis
        out["input_bits"] = lg.input_logical_bits(raw["initial_state"], exp.input_basis)
        # 1 = every check of the input basis is +1 on the input (code-space input, e.g. SI Sec. 2.2)
        out["input_in_code_space"] = (~np.any(lg.input_check_syndrome(raw["initial_state"], exp.input_basis),
                                              axis=1)).astype(np.uint8)
    return out


def save_preprocessed(path, d):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    savemat(path, d, do_compression=True)


def load_preprocessed(path):
    d = loadmat(path)
    out = {"detectors": d["detectors"].astype(np.uint8), "logical_flip": d["logical_flip"].astype(np.uint8),
           "logical_readout": d["logical_readout"].astype(np.uint8),
           "observable_names": [str(np.ravel(x)[0]) for x in np.ravel(d["observable_names"])],
           "detector_layer": np.ravel(d["detector_layer"]).astype(np.int64),
           "num_rounds": int(np.ravel(d["num_rounds"])[0])}
    if "input_bits" in d:
        out["input_bits"] = d["input_bits"].astype(np.uint8)
    if "input_in_code_space" in d:
        out["input_in_code_space"] = np.ravel(d["input_in_code_space"]).astype(bool)
    return out


def _file_digest(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def _source_signature(files):
    return [f"{os.path.basename(f)}:{os.path.getsize(f)}:{_file_digest(f)}" for f in files]


def is_preprocessed(syn_path, files, required=(), circuit_sha1=None):
    """True if syn_path exists, contains the variables `required`, was made with the same circuit
    (circuit_sha1), and matches the current raw files (names, sizes, and SHA-1 digests)."""
    if not os.path.exists(syn_path):
        return False
    have = {v[0] for v in whosmat(syn_path)}
    if not set(required) | {"source", "circuit_sha1"} <= have:
        return False
    d = loadmat(syn_path, variable_names=["source", "circuit_sha1"])
    if circuit_sha1 is not None and str(np.ravel(d["circuit_sha1"])[0]) != circuit_sha1:
        return False
    if not files:
        return False
    old = [str(np.ravel(x)[0]) for x in np.ravel(d["source"])]
    return old == _source_signature(files)


def preprocess_to_file(exp: lg.ExperimentCircuit, files, syn_path):
    """Load the raw files of one dataset, preprocess them and save syn_path."""
    pre = preprocess(exp, load_raw(files))
    pre["source"] = np.array(_source_signature(files), dtype=object)
    pre["circuit_sha1"] = circuit_digest(exp)
    save_preprocessed(syn_path, pre)
    return pre


def detection_fraction_per_layer(d):
    """Mean detection probability of the detectors of each layer (1..R rounds, R+1 final readout)."""
    det, layer = d["detectors"], np.asarray(d["detector_layer"])
    return {int(l): float(det[:, layer == l].mean()) for l in np.unique(layer)}


# Decoding with checkpoints (same format as Exp_memory/Exp_results/{tag}/N{N}_decoded.mat)
def add_decoder_args(ap, default_decoder="auto"):
    ap.add_argument("--decoder", default=default_decoder, choices=["auto", "ml", "relay"],
                    help="ml: exact maximum-likelihood lookup table (small DEMs, at most "
                         f"{ML_MAX_BITS} detectors + observables); relay: Relay-BP + MIP fallback; "
                         "auto: ml when the DEM is small enough, else relay")
    ap.add_argument("--chunk", type=int, default=1000,
                    help="shots per parallel Relay-BP batch; use several times the number of cores")
    ap.add_argument("--threads", type=int, default=0, help="Relay-BP threads (sets RAYON_NUM_THREADS); 0 = all cores")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                    help="processes for the MIP fallback (default: all cores)")
    ap.add_argument("--mip-time-limit", type=float, default=DEFAULT_MIP_TIME_LIMIT,
                    help="seconds per MIP solve (default 300); at the limit the best feasible solution found is "
                         "used; 0 = no limit")
    ap.add_argument("--no-mip", action="store_true", help="Relay-BP only")
    for name, val in RelayConfig().to_dict().items():
        ap.add_argument("--relay-" + name.replace("_", "-"), type=type(val), default=val)


def decoder_settings(args):
    if args.threads > 0:   # relay_bp's thread pool reads this variable when it is created
        os.environ["RAYON_NUM_THREADS"] = str(args.threads)
    relay = RelayConfig(**{k: getattr(args, "relay_" + k) for k in RelayConfig().to_dict()})
    mip = MipConfig(enabled=not args.no_mip, time_limit=args.mip_time_limit, workers=max(1, args.workers))
    return relay, mip


def ml_lookup_table(dem):
    """Exact maximum-likelihood decoder of a small DEM. The probability of every combination of
    detection events and observable flips is computed exactly (all error mechanisms are
    independent, so the distribution is the XOR-convolution of the mechanisms); for every detector
    pattern the most likely observable pattern is kept. Returns (best observable pattern for each
    detector pattern as an integer array of length 2^D, probability that ML decoding is correct)."""
    D, K = dem.num_detectors, dem.num_observables
    nbits = D + K
    if nbits > ML_MAX_BITS:
        raise ValueError(f"DEM too large for a lookup table ({D} detectors + {K} observables); use --decoder relay")
    masks = {}
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        m = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                m ^= 1 << t.val
            elif t.is_logical_observable_id():
                m ^= 1 << (D + t.val)
        if m:
            q = masks.get(m, 0.0)
            masks[m] = q * (1 - p) + p * (1 - q)       # mechanisms with the same effect combine
    P = np.zeros(1 << nbits)
    P[0] = 1.0
    idx = np.arange(1 << nbits)
    for m, p in masks.items():
        P = (1 - p) * P + p * P[idx ^ m]
    P = P.reshape(1 << K, 1 << D)                      # [observable pattern, detector pattern]
    return P.argmax(axis=0).astype(np.int64), float(P.max(axis=0).sum())


def ml_decode(table, det, num_obs):
    syn = (np.asarray(det, dtype=np.int64) << np.arange(det.shape[1], dtype=np.int64)).sum(axis=1)
    best = table[syn]
    return ((best[:, None] >> np.arange(num_obs)) & 1).astype(np.uint8)


def config_hash(**cfg):
    return hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _save_checkpoint(path, c):
    tmp = path[:-len(".mat")] + ".tmp.mat"
    savemat(tmp, c, do_compression=True, oned_as="column")
    os.replace(tmp, path)


def load_checkpoint(path, num_obs=None):
    d = loadmat(path)
    scalar = lambda k: np.ravel(d[k])[0]
    n = int(scalar("num_shots"))
    pred = d["pred"].astype(np.uint8)
    k = pred.size // n if n else (num_obs or 0)
    return {"num_shots": n, "done": int(scalar("done")),
            "pred": pred.reshape(n, k),
            "relay_converged": d["relay_converged"].ravel().astype(bool),
            "mip_attempted": d["mip_attempted"].ravel().astype(bool),
            "mip_success": d["mip_success"].ravel().astype(bool),
            "mip_timeout": (d["mip_timeout"].ravel().astype(bool) if "mip_timeout" in d
                            else np.zeros(n, bool)),
            "relay_iterations": d["relay_iterations"].ravel().astype(np.int64),
            "relay_seconds": float(scalar("relay_seconds")), "mip_seconds": float(scalar("mip_seconds")),
            "config_hash": str(scalar("config_hash")) if "config_hash" in d else "",
            "decoder": str(scalar("decoder")) if "decoder" in d else "relay"}


def decode_dataset(name, dm: lg.DemMatrices, det, obs_true, ckpt_path, cfg_hash, relay, mip, chunk=1000,
                   decoder="relay", exact_hash=None):
    """Decode one dataset. decoder = "relay": Relay-BP on all shots in checkpointed batches, then
    the deferred MIP fallback for the non-converged shots; "ml": exact maximum-likelihood lookup
    table (ml_lookup_table). Re-running resumes from the checkpoint; a checkpoint with another
    hash (decoder settings, DEM or detector data, see run_datasets) or another number of shots
    stops the run. exact_hash: hash of the same settings without an MIP time limit; a checkpoint
    carries it as long as none of its MIP solves stopped at the time limit (its MIP solutions are
    then proven optimal), so it is valid for any time limit."""
    exact_hash = exact_hash or cfg_hash
    det = np.ascontiguousarray(det, dtype=np.uint8)
    obs_true = np.asarray(obs_true, dtype=np.uint8)
    n, k = det.shape[0], obs_true.shape[1]
    assert det.shape[1] == dm.dem.num_detectors and k == dm.dem.num_observables, (
        f"{name}: data has {det.shape[1]} detectors / {k} observables, the DEM "
        f"{dm.dem.num_detectors} / {dm.dem.num_observables}")
    if os.path.exists(ckpt_path):
        c = load_checkpoint(ckpt_path, k)
        if c["num_shots"] != n:
            raise SystemExit(f"{ckpt_path} was made with a different number of shots; delete it to restart")
        if c["config_hash"] not in (cfg_hash, exact_hash):
            raise SystemExit(f"{ckpt_path} was decoded with other decoder settings, another detector error model "
                             f"(circuit or noise) or other data; delete it (or the whole folder "
                             f"{os.path.dirname(ckpt_path)}) to decode again, or use another --results-dir")
    else:
        c = dict(num_shots=n, done=0, pred=np.zeros((n, k), np.uint8), relay_converged=np.zeros(n, bool),
                 mip_attempted=np.zeros(n, bool), mip_success=np.zeros(n, bool), mip_timeout=np.zeros(n, bool),
                 relay_iterations=np.zeros(n, np.int64), relay_seconds=0.0, mip_seconds=0.0, config_hash=exact_hash,
                 decoder=decoder)
    if c["done"] >= n and (decoder == "ml" or not (mip.enabled and np.any(~c["relay_converged"] & ~c["mip_attempted"]))):
        c["obs_true"] = obs_true
        return c                                           # already finished
    if decoder == "ml":
        t0 = time.time()
        table, p_ok = ml_lookup_table(dm.dem)
        c["pred"] = ml_decode(table, det, k)
        c["relay_converged"] = np.ones(n, bool)            # not used by the ML decoder
        c["relay_seconds"] = time.time() - t0
        c["done"] = n
        _save_checkpoint(ckpt_path, c)
        fails = np.any(c["pred"] != obs_true, axis=1).mean()
        print(f"{name}: {n} shots, {dm.dem.num_detectors} detectors; exact ML lookup table "
              f"({time.time() - t0:.1f} s): failure rate {fails:.4f} (model: {1 - p_ok:.4f})", flush=True)
        c["obs_true"] = obs_true
        return c

    cascade = CascadeDecoder(dm.check_matrix, dm.observables_matrix, dm.error_priors, relay, mip)
    done, t_start = int(c["done"]), time.time()
    session_start = done
    print(f"{name}: {n} shots, {dm.dem.num_detectors} detectors, {dm.check_matrix.shape[1]} error mechanisms; "
          f"Relay-BP resumes at shot {done}", flush=True)
    while done < n:
        stop = min(done + chunk, n)
        o, conv, iters, secs = cascade.relay_stage(det[done:stop])
        sl = slice(done, stop)
        c["pred"][sl], c["relay_converged"][sl], c["relay_iterations"][sl] = o, conv, iters
        c["relay_seconds"] = float(c["relay_seconds"]) + secs
        c["done"] = done = stop
        _save_checkpoint(ckpt_path, c)
        rate = (time.time() - t_start) / max(stop - session_start, 1)
        fails = np.any(c["pred"][:stop] != obs_true[:stop], axis=1).mean()
        print(f"  {name} Relay-BP {stop}/{n}  failure rate so far={fails:.4f}  non-converged="
              f"{int((~c['relay_converged'][:stop]).sum())}  ({rate * 1e3:.1f} ms/shot wall)", flush=True)
    todo = np.flatnonzero(~c["relay_converged"] & ~c["mip_attempted"]) if mip.enabled else []
    if len(todo):
        print(f"  {name} MIP fallback: {len(todo)} shots, {min(mip.workers, len(todo))} workers", flush=True)
        t1 = time.time()
        for j, (i, o, st, _) in enumerate(cascade.mip_stage(det, todo), 1):
            c["mip_attempted"][i] = True
            if st in TIME_LIMIT_STATUSES:  # stopped at the time limit: no longer valid without a limit
                c["mip_timeout"][i] = True
                c["config_hash"] = cfg_hash
            if o is not None:             # keep the Relay-BP guess if the MIP failed
                c["pred"][i] = o
                c["mip_success"][i] = True
            else:
                print(f"    shot {i}: MIP failed ({st}); Relay-BP prediction kept", flush=True)
            if j % 50 == 0:
                _save_checkpoint(ckpt_path, c)
        c["mip_seconds"] = float(c["mip_seconds"]) + (time.time() - t1)
        _save_checkpoint(ckpt_path, c)
        nt = int(c["mip_timeout"][todo].sum())
        nf = int((c["mip_timeout"][todo] & ~c["mip_success"][todo]).sum())   # no feasible solution in time
        note = (f"; {nt} stopped at the time limit of {mip.time_limit:g} s ("
                + (f"{nt - nf} with the best feasible solution, {nf} without one: Relay-BP guess kept)" if nf
                   else "best feasible solution used)")) if nt else ""
        print(f"  {name} MIP done: solved {int(c['mip_success'][todo].sum())}/{len(todo)} in {time.time() - t1:.1f}s"
              + note, flush=True)
    c["obs_true"] = obs_true
    return c


def summarize_decoded(c):
    """Basic numbers of one decoded dataset."""
    wrong = c["pred"] != c["obs_true"]
    n = wrong.shape[0]
    fail = int(np.any(wrong, axis=1).sum())
    P = fail / n if n else float("nan")
    return {"decoder": c.get("decoder", "relay"), "circuit_sha1": c.get("circuit_sha1"),
            "shots": n, "failures": fail, "P_fail": P, "P_fail_err": float(np.sqrt(P * (1 - P) / max(n, 1))),
            "per_observable_error": wrong.mean(axis=0).tolist(),
            "raw_per_observable_error": c["obs_true"].mean(axis=0).tolist(),
            "relay_converged": int(c["relay_converged"].sum()), "mip_attempted": int(c["mip_attempted"].sum()),
            "mip_success": int(c["mip_success"].sum()),
            "mip_timeout": int(np.sum(c.get("mip_timeout", 0))),
            "relay_seconds": float(c["relay_seconds"]), "mip_seconds": float(c["mip_seconds"])}


def logical_errors(c):
    """Per-shot logical errors after decoding (shots x observables, 1 = wrong)."""
    return (np.asarray(c["pred"], dtype=np.uint8) ^ np.asarray(c["obs_true"], dtype=np.uint8)).astype(np.uint8)


def _dataset_checkpoint_hashes(name, dm, det, obs, args, relay, mip):
    """Compute (decoder, cfg_hash, exact_hash) for one dataset and run configuration."""
    decoder = args.decoder
    if decoder == "auto":
        decoder = "ml" if dm.dem.num_detectors + dm.dem.num_observables <= ML_MAX_BITS else "relay"
    cfg = dict(name=name, max_shots=args.max_shots, decoder=decoder,
               noise=lg.NoiseParams().to_dict(),
               relay=relay.to_dict() if decoder == "relay" else None,
               source=["sim", args.simulate, args.seed] if args.simulate else "exp",
               dem=_sha1(dm.dem),
               data=_sha1(det.shape, obs.shape, np.ascontiguousarray(det, np.uint8).tobytes(),
                          np.ascontiguousarray(obs, np.uint8).tobytes()))
    mip_cfg = lambda t: {"enabled": mip.enabled, "time_limit": t} if decoder == "relay" else None
    return decoder, config_hash(mip=mip_cfg(mip.time_limit), **cfg), config_hash(mip=mip_cfg(0.0), **cfg)


def _entry_still_valid(name, s, circuit_fn, args=None, tag=None, raw_dir=None, raw_files_fn=None):
    """Check whether an earlier summary_{tag}.json entry for `name` still matches the current circuit,
    raw data files on disk, preprocessed syndrome cache, decoder configuration, and completed checkpoint."""
    try:
        exp = circuit_fn(name)
    except ValueError:
        return False
    digest = circuit_digest(exp)
    if s.get("circuit_sha1") != digest:
        return False
    if args is None or raw_dir is None or tag is None:
        return True
    if args.simulate:
        raw_path = os.path.join(raw_dir, f"{name}.mat")
        sig = f"shots={args.simulate} seed={args.seed} circuit={_sha1(exp.sim_circuit)}"
        if _sim_signature(raw_path) != sig:
            return False
        files = [raw_path]
    else:
        try:
            files = raw_files_fn(name) if raw_files_fn else find_raw_files(raw_dir, name)
        except Exception:  # e.g. RBLabelError / InputLabelError on corrupted raw files
            return False
    if not files:
        return False
    syn_path = os.path.join(raw_dir, "syndrome", f"{name}_syndrome.mat")
    required = ("input_in_code_space",) if exp.input_basis is not None else ()
    if not is_preprocessed(syn_path, files, required, digest):
        return False
    ckpt_path = os.path.join(args.results_dir, tag, f"{name}_decoded.mat")
    if not os.path.isfile(ckpt_path):
        return False
    d = load_preprocessed(syn_path)
    det, obs = d["detectors"], d["logical_flip"]
    if args.max_shots:
        det, obs = det[:args.max_shots], obs[:args.max_shots]
    if s.get("shots") != len(obs):
        return False
    relay, mip = decoder_settings(args)
    dm = lg.build_dem(exp)
    decoder, h, h_exact = _dataset_checkpoint_hashes(name, dm, det, obs, args, relay, mip)
    if s.get("decoder") and s.get("decoder") != decoder:
        return False
    c = load_checkpoint(ckpt_path, obs.shape[1])
    if c["num_shots"] != len(obs) or int(c["done"]) < len(obs):
        return False
    if decoder == "relay" and mip.enabled and np.any(~c["relay_converged"] & ~c["mip_attempted"]):
        return False
    return c["config_hash"] in (h, h_exact)


def update_summary(path, entries, circuit_fn, args=None, tag=None, raw_dir=None, raw_files_fn=None):
    """Write results/summary_{tag}.json: the new entries {name: dict} plus earlier entries of other
    datasets whose circuit, raw data signature, syndrome cache, and decoded checkpoint all match the
    current run; stale entries are dropped with a message."""
    summary, stale = {}, []
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        for name, s in old.items():
            if name in entries:
                continue
            if _entry_still_valid(name, s, circuit_fn, args=args, tag=tag, raw_dir=raw_dir,
                                  raw_files_fn=raw_files_fn):
                summary[name] = s
            else:
                stale.append(name)
    if stale:
        print(f"dropped {len(stale)} earlier entries of {os.path.basename(path)} whose circuit, raw data, or "
              f"decoder settings no longer match (decode them again): "
              f"{', '.join(stale[:8])}{' ...' if len(stale) > 8 else ''}", flush=True)
    summary.update(entries)
    with open(path, "w") as f:
        json.dump(dict(sorted(summary.items())), f, indent=1)
    return summary


# Driver used by the decode_experiment.py scripts of the experiment folders
def parse_ints(s):
    """'1-5', '0,3,5' or '0-2,7' -> list of ints."""
    out = []
    for part in str(s).split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += range(int(a), int(b) + 1)
        elif part:
            out.append(int(part))
    return out


def parse_choices(s, allowed, what):
    """'a,b' -> ['a', 'b']; every item must be one of `allowed`."""
    items = [x.strip() for x in s.split(",") if x.strip()]
    bad = [x for x in items if x not in allowed]
    if bad:
        raise SystemExit(f"unknown {what}: {', '.join(bad)} (choose from {', '.join(allowed)})")
    return items


def add_run_args(ap, here, results="results", seed=0, default_decoder="auto"):
    """Options of the decode_experiment.py scripts: data, output, simulation and decoder."""
    ap.add_argument("--raw-dir", default=os.path.join(here, "Exp_data"))
    ap.add_argument("--results-dir", default=os.path.join(here, results),
                    help=f"checkpoints and summary (default: {results}/)")
    ap.add_argument("--simulate", type=int, default=0,
                    help="instead of the experiment, sample this many shots per dataset from the noisy "
                         "circuit (LG_BB_codes.sample_raw)")
    ap.add_argument("--seed", type=int, default=seed)
    ap.add_argument("--max-shots", type=int, default=0, help="decode only the first shots (testing)")
    ap.add_argument("--allow-missing", action="store_true",
                    help="skip selected datasets with missing/invalid raw data instead of exiting with an error")
    add_decoder_args(ap, default_decoder)


def setup_run(args, here):
    """Tag of a decode run (exp or sim{S}, + _first{K} with --max-shots) and its raw-data folder
    (simulated raw data: sim_data/sim{S})."""
    source = f"sim{args.simulate}" if args.simulate else "exp"
    tag = source + (f"_first{args.max_shots}" if args.max_shots else "")
    return tag, os.path.join(here, "sim_data", source) if args.simulate else args.raw_dir


def run_datasets(names, circuit_fn, args, tag, raw_dir, raw_files_fn=None):
    """Preprocess (if needed) and decode every dataset in `names` with the options of add_run_args.

    circuit_fn(name) -> ExperimentCircuit. Raw data: raw_files_fn(name) if given, otherwise
    {name}.mat / {name}_*.mat in raw_dir; with --simulate they are first sampled from the circuit
    into raw_dir/{name}.mat (seed derived from --seed and the dataset name, so a dataset gets the
    same data whichever other datasets are run). The preprocessed data are cached in
    raw_dir/syndrome/{name}_syndrome.mat. Returns {name: decoded checkpoint dict} and writes
    results_dir/{tag}/{name}_decoded.mat."""
    relay, mip = decoder_settings(args)
    simulate, seed, max_shots = args.simulate, args.seed, args.max_shots
    print(f"[{tag}] {len(names)} datasets; decoder={args.decoder} cores={os.cpu_count()} "
          f"relay_threads={args.threads or 'all'} mip_workers={mip.workers} chunk={args.chunk}\n"
          f"relay={relay.to_dict()}\nmip={mip.to_dict()}", flush=True)
    syndrome_dir = os.path.join(raw_dir, "syndrome")
    out_dir = os.path.join(args.results_dir, tag)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(syndrome_dir, exist_ok=True)
    decoded = {}
    for name in names:
        exp = circuit_fn(name)
        digest = circuit_digest(exp)
        syn_path = os.path.join(syndrome_dir, f"{name}_syndrome.mat")
        if simulate:
            raw_path = os.path.join(raw_dir, f"{name}.mat")
            sig = f"shots={simulate} seed={seed} circuit={_sha1(exp.sim_circuit)}"
            if _sim_signature(raw_path) != sig:
                save_raw(raw_path, lg.sample_raw(exp, simulate, int(_sha1(seed, name), 16) % 2 ** 63),
                         sim_signature=sig)
            files = [raw_path]
        else:
            files = raw_files_fn(name) if raw_files_fn else find_raw_files(raw_dir, name)
        required = ("input_in_code_space",) if exp.input_basis is not None else ()
        if not files:
            if getattr(args, "allow_missing", False):
                print(f"{name}: no raw data found, skipped", flush=True)
                continue
            raise SystemExit(f"{name}: no raw data found in {raw_dir}")
        if not is_preprocessed(syn_path, files, required, digest):
            preprocess_to_file(exp, files, syn_path)
        d = load_preprocessed(syn_path)
        det, obs = d["detectors"], d["logical_flip"]
        if max_shots:
            det, obs = det[:max_shots], obs[:max_shots]
        dm = lg.build_dem(exp)
        decoder, h, h_exact = _dataset_checkpoint_hashes(name, dm, det, obs, args, relay, mip)
        decoded[name] = decode_dataset(name, dm, det, obs, os.path.join(out_dir, f"{name}_decoded.mat"), h,
                                       relay, mip, args.chunk, decoder, exact_hash=h_exact)
        decoded[name]["circuit_sha1"] = digest
        if "input_bits" in d:
            decoded[name]["input_bits"] = d["input_bits"][:len(obs)]
        if "input_in_code_space" in d:
            decoded[name]["input_in_code_space"] = d["input_in_code_space"][:len(obs)]
        decoded[name]["logical_readout"] = d["logical_readout"][:len(obs)]
        decoded[name]["any_detection"] = det.any(axis=1)
    return decoded


def save_summary(results_dir, tag, entries, circuit_fn, analysis, args=None, raw_dir=None, raw_files_fn=None):
    """Write results_dir/summary_{tag}.json (update_summary) and name the next step."""
    path = os.path.join(results_dir, f"summary_{tag}.json")
    update_summary(path, entries, circuit_fn, args=args, tag=tag, raw_dir=raw_dir, raw_files_fn=raw_files_fn)
    print(f"saved {path}\nnext: python {analysis} --tag {tag}", flush=True)


def load_summary(results_dir, tag):
    """results_dir/summary_{tag}.json, written by decode_experiment.py."""
    path = os.path.join(results_dir, f"summary_{tag}.json")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found: run decode_experiment.py first")
    with open(path) as f:
        return json.load(f)
