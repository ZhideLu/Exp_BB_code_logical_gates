"""Circuit-level Pauli simulation of the memory experiment, with the circuit and the noise parameters
that decode the experimental data: ../exp_circuit.py (X6 not measured, check qubits not reset) and
exp_circuit.NoiseParams() (the averages of ../../Experiment_params/experiment setup.md). Two steps:

1. generate -> Sim_data/
   Simulated raw data in the format of ../Exp_data: {N}cycle_merged_{X|Z}.mat with initial_state,
   check_readouts and final_state (uint8). Every shot starts from a uniformly random product state
   (|0>/|1> in the Z basis, |+>/|-> in the X basis, as in the experiment), recorded by a noiseless
   readout of the prepared state. The preprocessing of ../Exp_data/data_preprocess.py gives
   Sim_data/syndrome/{N}cycle_{X|Z}_syndrome.mat, the input of decode_experiment.py, and
   Sim_data/sim_info.json lists the noise parameters, shots and seed of every file.
   Default: N = 1..6 in both bases, 40,000 shots per file (--shots 0 matches the experimental file
   of the same N and basis).

2. decode -> Sim_results/
   ../decode_experiment.py on Sim_data/syndrome, i.e. the decoder of the experiment (Relay-BP, the
   MIP decoder for the shots on which Relay-BP does not converge, checkpoints, fit), with the tag
   sim_{basis}_{decoding}: Sim_results/sim_{basis}_{decoding}/N{N}_decoded.mat (checkpoints),
   Sim_results/logical_error_sim_{basis}_{decoding}.json / .mat, and the figure
   Sim_results/fig_logical_error_sim_{basis}_{decoding}.pdf (experiment of ../Exp_results, if decoded,
   and simulation). It stops if Sim_data was generated with noise parameters other than
   exp_circuit.NoiseParams(), the priors of the decoder.

Usage
-----
    python Pauli_sim.py generate                            # Z and X, N = 1..6, 40,000 shots per file
    python Pauli_sim.py generate --shots 0                  # match experimental shot count per file
    python Pauli_sim.py generate --basis Z --shots 100000   # custom fixed number of shots per file
    python Pauli_sim.py decode                              # both bases, N = 1..6
    python Pauli_sim.py decode --workers 100 --chunk 5000   # many-core server
    python Pauli_sim.py decode --basis X --cycles 1,2,3 --max-shots 200 --no-plot   # quick test

generate: --basis (default Z,X), --cycles (1-6 or 1,2,3), --shots (default: 40000; 0 = as Exp_data), --seed,
--data-dir, --force (replace files generated with other settings; without it they are kept when
the settings agree, otherwise the run stops).
decode: --basis, --cycles, --decoding (XYZ or XZ), --max-shots, --data-dir, --results-dir,
--no-plot; any other option goes to decode_experiment.py (--fit-cycles, --threads, --workers,
--chunk, --no-mip, --mip-time-limit, --relay-*). Re-running resumes from the checkpoints.
"""

import argparse
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import stim
from scipy.io import loadmat, savemat, whosmat

HERE = os.path.dirname(os.path.abspath(__file__))
MEMORY = os.path.dirname(HERE)                                   # Exp_memory
sys.path[:0] = [MEMORY, os.path.join(MEMORY, "Exp_data")]       # its exp_circuit and data_preprocess

import data_preprocess as dp
import exp_circuit as ec

SIM_DATA = os.path.join(HERE, "Sim_data")
SIM_RESULTS = os.path.join(HERE, "Sim_results")
EXP_DATA = os.path.join(MEMORY, "Exp_data")
INFO_FILE = "sim_info.json"
LABEL = "sim"                   # tag of the decoded results: sim_{basis}_{decoding}
DATA = ec.DATA_L + ec.DATA_R
NOISELESS = ec.NoiseParams(**{f.name: 0.0 for f in dataclasses.fields(ec.NoiseParams)})
SETTINGS = ("basis", "cycle_num", "shots", "seed", "noise")       # what makes two files the same


def parse_cycles(text):
    """'1-6' or '1,2,3' -> sorted list of N."""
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


def parse_bases(text):
    bases = [b.strip().upper() for b in text.split(",") if b.strip()]
    if not bases or any(b not in ("Z", "X") for b in bases):
        raise SystemExit(f"invalid --basis {text!r}")
    return bases


# Raw data of the experimental circuit
def _strip(circuit):
    """The circuit without its DETECTOR and OBSERVABLE_INCLUDE annotations."""
    out = stim.Circuit()
    for inst in circuit:
        if inst.name not in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            out.append(inst)
    return out


def _memory_circuit(num_cycles, basis, noise, random_input):
    """exp_circuit.build_memory_circuit, optionally with a random product input that is read out."""
    c = stim.Circuit()
    c.append("R", ec.XCHECK + DATA + ec.ZCHECK)
    c.append("R", [ec._ancilla(cyc, q) for cyc in range(num_cycles) for q in ec.XCHECK + ec.ZCHECK])
    if basis == "X":
        c.append("H", DATA)
    if random_input:   # |0>/|1> (Z) or |+>/|-> (X), probability 1/2 each, recorded without noise
        c.append("X_ERROR" if basis == "Z" else "Z_ERROR", DATA, 0.5)
        c.append("M" if basis == "Z" else "MX", DATA)
    for cyc in range(num_cycles):
        c += ec._cycle_circuit(cyc, basis, noise)
        if cyc < num_cycles - 1:
            c.append("DEPOLARIZE1", DATA, noise.p_DD)
    c += ec._final_measurement(num_cycles, basis, noise)
    return _strip(c)


def raw_circuit(num_cycles, basis, noise):
    """Circuit whose measurement record is one row of an experimental raw file: the prepared product
    state (initial_state, 18), the raw check readouts of rounds 1..N (17 per round, X0..X5 X7 X8
    Z0..Z8, accumulated: no reset), the data readout (final_state, 18). Detectors and observables
    come from the preprocessing, as for the experiment."""
    plain = _memory_circuit(num_cycles, basis, noise, random_input=False)
    if str(plain) != str(_strip(ec.build_memory_circuit(num_cycles, basis, noise, "XYZ"))):
        raise SystemExit("Pauli_sim.raw_circuit no longer matches exp_circuit.build_memory_circuit; "
                         "update _memory_circuit in Pauli_sim.py")
    return _memory_circuit(num_cycles, basis, noise, random_input=True)


def sample_raw(num_cycles, basis, noise, shots, seed):
    """initial_state (shots x 18), check_readouts (shots x 17N), final_state (shots x 18), uint8."""
    m = raw_circuit(num_cycles, basis, noise).compile_sampler(seed=seed).sample(shots).astype(np.uint8)
    n_chk = ec.NUM_CHECKS * num_cycles
    assert m.shape == (shots, 2 * ec.N_DATA + n_chk)
    return {"initial_state": m[:, :ec.N_DATA], "check_readouts": m[:, ec.N_DATA:ec.N_DATA + n_chk],
            "final_state": m[:, ec.N_DATA + n_chk:]}


def check_noiseless(num_cycles, basis, shots=256):
    """Without noise every detector and every logical flip of the preprocessed raw data is 0."""
    raw = sample_raw(num_cycles, basis, NOISELESS, shots, seed=1)
    out = dp.preprocess(raw["initial_state"], raw["check_readouts"], raw["final_state"], basis)
    if out["detectors"].any() or out["logical_flip"].any() or not raw["initial_state"].any():
        raise SystemExit(f"noiseless check failed for N = {num_cycles}, {basis} basis")


def experiment_shots(num_cycles, basis):
    path = os.path.join(EXP_DATA, f"{num_cycles}cycle_merged_{basis}.mat")
    if not os.path.isfile(path):
        return 0
    return int(loadmat(path, variable_names=["final_state"])["final_state"].shape[0])


def load_info(data_dir):
    path = os.path.join(data_dir, INFO_FILE)
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return json.load(f)


def save_info(data_dir, info):
    path = os.path.join(data_dir, INFO_FILE)
    with open(path + ".tmp", "w") as f:
        json.dump(info, f, indent=1, sort_keys=True)
    os.replace(path + ".tmp", path)


def _file_signature(path):
    """Size and 16-hex-char SHA-1 digest of a file on disk."""
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return f"{os.path.getsize(path)}:{h.hexdigest()[:16]}"


def _syndrome_matches_raw(raw_path, syn_path, old_info):
    """True iff syn_path exists and was preprocessed from the exact current raw_path file."""
    if not (os.path.isfile(raw_path) and os.path.isfile(syn_path)):
        return False
    cur_sig = _file_signature(raw_path)
    syn_vars = {v[0] for v in whosmat(syn_path)}
    if "raw_sig" in syn_vars:
        syn_sig = str(np.ravel(loadmat(syn_path, variable_names=["raw_sig"])["raw_sig"])[0])
        return syn_sig == cur_sig
    if old_info and "raw_sig" in old_info and old_info["raw_sig"] != cur_sig:
        return False
    raw_vars = {v[0] for v in whosmat(raw_path)}
    if "sim_info" not in raw_vars or "sim_info" not in syn_vars:
        return False
    r_info = str(np.ravel(loadmat(raw_path, variable_names=["sim_info"])["sim_info"])[0])
    s_info = str(np.ravel(loadmat(syn_path, variable_names=["sim_info"])["sim_info"])[0])
    if r_info != s_info:
        return False
    raw_n = next((s[0] for k, s, _ in whosmat(raw_path) if k == "final_state"), -1)
    syn_n = next((s[0] for k, s, _ in whosmat(syn_path) if k == "logical_flip"), -2)
    return raw_n == syn_n


def _preprocess_raw_to_syndrome(raw_path, syn_path, basis, N, entry):
    """Preprocess an existing raw simulated .mat file into syn_path and record raw_path's content signature."""
    d = loadmat(raw_path, variable_names=["initial_state", "check_readouts", "final_state"])
    out = dp.preprocess(d["initial_state"], d["check_readouts"], d["final_state"], basis)
    if out["cycle_num"] != N:
        raise SystemExit(f"{raw_path}: expected cycle_num = {N}, got {out['cycle_num']}")
    raw_sig = _file_signature(raw_path)
    entry["raw_sig"] = raw_sig
    meta = {"sim_info": json.dumps({k: v for k, v in entry.items() if k != "raw_sig"}, sort_keys=True),
            "raw_sig": raw_sig}
    savemat(syn_path, {**out, **meta}, do_compression=True)
    return out


# Steps
def generate(args):
    bases, cycles = parse_bases(args.basis), parse_cycles(args.cycles)
    noise = ec.NoiseParams()
    data_dir = os.path.abspath(args.data_dir)
    syn_dir = os.path.join(data_dir, "syndrome")
    os.makedirs(syn_dir, exist_ok=True)
    info = load_info(data_dir)
    print(f"noise = exp_circuit.NoiseParams() = {noise.to_dict()}", flush=True)
    for basis in bases:
        for N in cycles:
            shots = args.shots or experiment_shots(N, basis)
            if not shots:
                raise SystemExit(f"no {N}cycle_merged_{basis}.mat in {EXP_DATA} to take the number of shots "
                                 f"from; give --shots")
            seed = args.seed + 10 * N + (0 if basis == "Z" else 1)
            name = f"{N}cycle_merged_{basis}.mat"
            raw_path = os.path.join(data_dir, name)
            syn_path = os.path.join(syn_dir, f"{N}cycle_{basis}_syndrome.mat")
            settings = {"basis": basis, "cycle_num": N, "shots": int(shots), "seed": int(seed),
                        "noise": noise.to_dict()}
            old = info.get(name)
            exists = os.path.isfile(raw_path) or os.path.isfile(syn_path)
            if exists and not args.force:
                if old is None:
                    raise SystemExit(f"{raw_path} exists without an entry in {INFO_FILE}; use --force to replace it")
                changed = {k: old.get(k) for k in SETTINGS if old.get(k) != settings[k]}
                if changed:
                    raise SystemExit(f"{name} was generated with other settings {changed}; use --force to replace "
                                     f"it (and delete the decoded results of Sim_results)")
                if _syndrome_matches_raw(raw_path, syn_path, old):
                    if old.get("raw_sig") != _file_signature(raw_path):
                        old["raw_sig"] = _file_signature(raw_path)
                        save_info(data_dir, info)
                    print(f"{name:22s} up to date ({shots} shots), kept", flush=True)
                    continue
                if os.path.isfile(raw_path):
                    _preprocess_raw_to_syndrome(raw_path, syn_path, basis, N, old)
                    save_info(data_dir, info)
                    print(f"{name:22s} raw file changed or syndrome missing -> syndrome refreshed ({shots} shots)",
                          flush=True)
                    continue
            check_noiseless(N, basis)
            t0 = time.time()
            raw = sample_raw(N, basis, noise, shots, seed)
            entry = dict(settings, created=time.strftime("%Y-%m-%d %H:%M:%S"), stim=stim.__version__,
                         circuit="exp_circuit.py memory circuit with a uniformly random product input")
            meta = {"sim_info": json.dumps(entry, sort_keys=True)}
            savemat(raw_path, {**raw, **meta}, do_compression=True)
            raw_sig = _file_signature(raw_path)
            out = dp.preprocess(raw["initial_state"], raw["check_readouts"], raw["final_state"], basis)
            assert out["cycle_num"] == N
            savemat(syn_path, {**out, **meta, "raw_sig": raw_sig}, do_compression=True)
            entry["raw_sig"] = raw_sig
            info[name] = entry
            save_info(data_dir, info)
            syn, same = out["syndrome"], out["stabilizer_mask"][0].astype(bool)
            per_layer = ", ".join(f"{syn[:, j, same].mean():.3f}" for j in range(syn.shape[1]))
            print(f"{name:22s} shots={shots:6d} seed={seed}  detection prob per layer=[{per_layer}]  "
                  f"raw logical flip rate={np.round(out['logical_flip'].mean(axis=0), 3).tolist()}  "
                  f"({time.time() - t0:.1f} s)", flush=True)
    print(f"Sim_data ready: {data_dir}\nnext: python Pauli_sim.py decode", flush=True)


def plot(results_dir, basis, decoding, tag):
    """Figure of the simulation, with the experiment of ../Exp_results if it has been decoded."""
    try:
        from plot_logical_error import plot_from_results
        plot_from_results(results_dir, basis, decoding,
                          sim_json=os.path.join(results_dir, f"logical_error_{tag}.json"),
                          exp_json=os.path.join(MEMORY, "Exp_results", f"logical_error_exp_{basis}_{decoding}.json"),
                          out_stem=os.path.join(results_dir, f"fig_logical_error_{tag}"))
    except Exception as exc:          # the figure is optional (e.g. no matplotlib on the server)
        print(f"(plot skipped: {exc})", flush=True)


def decode(args, passthrough):
    bases, cycles = parse_bases(args.basis), parse_cycles(args.cycles)
    data_dir, results_dir = os.path.abspath(args.data_dir), os.path.abspath(args.results_dir)
    syn_dir = os.path.join(data_dir, "syndrome")
    info, noise = load_info(data_dir), ec.NoiseParams().to_dict()
    for basis in bases:                 # the data must exist and come from the priors of the decoder
        for N in cycles:
            name = f"{N}cycle_merged_{basis}.mat"
            raw_path = os.path.join(data_dir, name)
            syn_path = os.path.join(syn_dir, f"{N}cycle_{basis}_syndrome.mat")
            if name not in info or not os.path.isfile(raw_path):
                raise SystemExit(f"no simulated data for N = {N}, {basis} basis in {data_dir}; "
                                 f"run: python Pauli_sim.py generate")
            if info[name]["noise"] != noise:
                raise SystemExit(f"{name} was generated with noise {info[name]['noise']}, but the decoder uses "
                                 f"exp_circuit.NoiseParams() = {noise}; regenerate: python Pauli_sim.py generate --force")
            if not _syndrome_matches_raw(raw_path, syn_path, info[name]):
                print(f"{name:22s} refreshing stale or missing syndrome before decoding", flush=True)
                _preprocess_raw_to_syndrome(raw_path, syn_path, basis, N, info[name])
                save_info(data_dir, info)
    os.makedirs(results_dir, exist_ok=True)
    for basis in bases:
        cmd = [sys.executable, "-u", os.path.join(MEMORY, "decode_experiment.py"), "--basis", basis,
               "--decoding", args.decoding, "--cycles", ",".join(map(str, cycles)), "--syndrome-dir", syn_dir,
               "--results-dir", results_dir, "--label", LABEL, "--no-plot"]
        if args.max_shots:
            cmd += ["--max-shots", str(args.max_shots)]
        cmd += passthrough
        print(" ".join(cmd), flush=True)
        if subprocess.run(cmd).returncode:
            raise SystemExit(f"decode_experiment.py failed for the {basis} basis")
        if not args.no_plot:
            tag = f"{LABEL}_{basis}_{args.decoding}" + (f"_first{args.max_shots}" if args.max_shots else "")
            plot(results_dir, basis, args.decoding, tag)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    g = sub.add_parser("generate", help="simulated raw data and syndromes -> Sim_data/")
    g.add_argument("--basis", default="Z,X")
    g.add_argument("--cycles", default="1-6")
    g.add_argument("--shots", type=int, default=40000,
                   help="shots per file (default: 40000; 0 = match the experimental file)")
    g.add_argument("--seed", type=int, default=20261110, help="file seed = seed + 10 N + (0 for Z, 1 for X)")
    g.add_argument("--data-dir", default=SIM_DATA)
    g.add_argument("--force", action="store_true", help="replace files generated with other settings")
    d = sub.add_parser("decode", help="decode Sim_data with decode_experiment.py -> Sim_results/")
    d.add_argument("--basis", default="Z,X")
    d.add_argument("--cycles", default="1-6")
    d.add_argument("--decoding", default="XYZ", choices=["XYZ", "XZ"])
    d.add_argument("--max-shots", type=int, default=0, help="decode only the first shots (testing)")
    d.add_argument("--data-dir", default=SIM_DATA)
    d.add_argument("--results-dir", default=SIM_RESULTS)
    d.add_argument("--no-plot", action="store_true")
    args, rest = ap.parse_known_args(sys.argv[1:] if argv is None else argv)
    if args.step == "generate":
        if rest:
            ap.error(f"unrecognized arguments: {' '.join(rest)}")
        generate(args)
    else:
        decode(args, rest)


if __name__ == "__main__":
    main()
