"""Datasets of the transversal-gate experiments (Methods: Benchmarking of transversal logical gates) and their circuits
(../LG_BB_codes.py). Shared by Exp_data/data_preprocess.py, decode_experiment.py,
analyze_detection.py, analyze_logical.py and analyze_rb.py.

  RB_m0                  |0000>_L -> 1 round -> Z readout (m = 0, no gate)
  RB_m{m}_seq{s:02d}     |0000>_L -> 1 round -> m x [g_k + 1 round] -> recovery -> Z readout,
                         sequence s (0..19) of rand_sequence/rb_sequences.json, m = 1..5
  M_memory_N{N}          |0000>_L -> 1 round -> HSH -> N rounds -> (HSH)^-1 -> Z readout
  memory_{Z|X}_N{N}      Z/X-basis memory with N rounds, measured together with the gate
                         experiments (memory references a_S, b_S of the analysis)
Measured: RB m = 1..5, M-memory N = 1..5, memory N = 2..6.

Raw data (format: Exp_data/{a,b,c}/README.md):
  RB_m{m}_seq{s:02d}     Exp_data/a/{m+1}cycle_m{m}_seq{s}.mat, one file per sequence (seq_id inside,
                         if present, must be s); the labels are first checked against the sequences
                         (check_rb_files, see below)
  M_memory_N{N}          Exp_data/b/{N+1}cycle_merged_Z.mat   (the file name counts all N + 1 rounds)
  memory_{Z|X}_N{N}      Exp_data/c/{N}cycle_merged_{Z|X}.mat
  any dataset            Exp_data/{name}.mat or its parts Exp_data/{name}_*.mat (per-dataset layout,
                         e.g. RB_m3_seq07.mat), if the files above do not exist

Label check of the RB data: the gate between two rounds can be read off the syndromes. After a
transversal gate of class R1 (time order), the X and Z checks of the next round equal (no errors)
                I      H      S      (H,S)  (S,H)  (H,S,H)
     X check    x      z      y      y      z      x
     Z check    z      x      z      x      y      y
where x, z are the X- and Z-check values on the same support before the gate and y = x + z + 1 the
value of their product (Y^6 = -X^6 Z^6). For every sequence, the class with the fewest mismatching
checks (X and Z checks without X6, Z6, averaged over its shots) must be the class of
rb_sequences.json at every step, with a margin of at least LABEL_MARGIN, and the final Z checks
must match the value that the recovery gate maps to Z (margin FINAL_MARGIN). Otherwise the shots
of that file are not (only) that sequence and the data are refused (RBLabelError);
EXP_TRANSVERSAL_NO_LABEL_CHECK=1 switches the check off.

All datasets leave X6 and Z6 out of the decoding (../Experiment_params/experiment setup.md); Z6 is still measured.
detection_circuit() gives the same experiments with every measured check in the detectors (for
the memory exactly the detectors of Exp_memory), used for the detection probabilities.
"""

import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import LG_BB_codes as lg
import exp_pipeline as pl

SEQ_FILE = os.path.join(HERE, "rand_sequence", "rb_sequences.json")
RAW_DIR = os.path.join(HERE, "Exp_data")
M_VALUES = (0, 1, 2, 3, 4, 5)      # every dataset that the circuits allow (all_names)
N_MMEM = (0, 1, 2, 3, 4, 5)
N_MEMORY = (1, 2, 3, 4, 5, 6)
NUM_SEQ = 20
EXCLUDE = lg.RB_EXCLUDE            # ("X6", "Z6")

# check values after a gate of class R1 (time order), in terms of the values before it (module docstring)
CLASSES = ("I", "H", "S", "H,S", "S,H", "H,S,H")
CLASS_SOURCES = {"I": ("x", "z"), "H": ("z", "x"), "S": ("y", "z"), "H,S": ("y", "x"), "S,H": ("z", "y"),
                 "H,S,H": ("x", "y")}

_SEQS = None


def sequences():
    global _SEQS
    if _SEQS is None:
        with open(SEQ_FILE) as f:
            _SEQS = json.load(f)
    return _SEQS


def _sequences_of_length(m):
    rows = sequences()["sequences"].get(str(m))
    if rows is None:
        raise ValueError(f"no RB sequences of length m = {m} in rand_sequence/rb_sequences.json "
                         f"(m = {', '.join(sequences()['sequences'])})")
    return rows


def sequence(m, s):
    """Sequence s of length m (rand_sequence/rb_sequences.json)."""
    for r in _sequences_of_length(m):
        if r["seq_id"] == s:
            return r
    raise ValueError(f"no RB sequence {s} of length m = {m}")


def rb_names(m_values=M_VALUES, seq_ids=None):
    names = []
    for m in m_values:
        if m == 0:
            names.append("RB_m0")
            continue
        for r in _sequences_of_length(m):
            if seq_ids is None or r["seq_id"] in seq_ids:
                names.append(f"RB_m{m}_seq{r['seq_id']:02d}")
    return names


def mmem_names(n_values=N_MMEM):
    return [f"M_memory_N{N}" for N in n_values]


def memory_names(n_values=N_MEMORY, bases="ZX"):
    return [f"memory_{b}_N{N}" for b in bases for N in n_values]


def parse(name):
    """name -> dict(kind, m, seq, N, basis)."""
    mt = re.fullmatch(r"RB_m(\d+)(?:_seq(\d+))?", name)
    if mt:
        return dict(kind="rb", m=int(mt.group(1)), seq=None if mt.group(2) is None else int(mt.group(2)))
    mt = re.fullmatch(r"M_memory_N(\d+)", name)
    if mt:
        return dict(kind="m_memory", N=int(mt.group(1)))
    mt = re.fullmatch(r"memory_([ZX])_N(\d+)", name)
    if mt:
        return dict(kind="memory", basis=mt.group(1), N=int(mt.group(2)))
    raise ValueError(f"unknown dataset name {name}")


def num_rounds(name):
    """Number of QEC rounds of a dataset (= the N of the {N}cycle_merged file names)."""
    p = parse(name)
    if p["kind"] == "rb":
        return p["m"] + 1
    if p["kind"] == "m_memory":
        return p["N"] + 1
    return p["N"]


def gate_classes(name):
    """Class R1 (time order, CLASSES) of the transversal gate in front of every layer of detectors:
    {layer: class} for the layers 2..R (gate between rounds layer-1 and layer) and R+1 (gate before
    the final readout, composed with nothing else); "I" where there is no gate."""
    p, R = parse(name), num_rounds(name)
    out = {layer: "I" for layer in range(2, R + 2)}
    if p["kind"] == "rb" and p["m"] > 0:
        r = sequence(p["m"], p["seq"])
        for k, c in enumerate(r["logical_classes"]):
            out[k + 2] = c
        out[R + 1] = r["recovery_class"]
    elif p["kind"] == "m_memory" and p["N"]:   # N = 0: HSH and its inverse back to back ("I")
        out[2] = out[R + 1] = "H,S,H"            # C21 = X HSH has R1 = (H,S,H)
    return out


def detector_type(name, layer, check):
    """same: the check is compared with the same check one round earlier (layer 1: with the
    prepared state; final layer: with the final data readout); swap: with the check of the other
    type on the same support (after H-type gates); mixed: with the product of the X and Z checks on
    the same support (after S-type gates)."""
    if layer == 1:
        return "same"
    cls = gate_classes(name).get(layer, "I")
    src = CLASS_SOURCES[cls][0 if check.startswith("X") else 1]
    own = "x" if check.startswith("X") else "z"
    return "same" if src == own else ("mixed" if src == "y" else "swap")


def memory_identical_rounds(name):
    """Number of rounds L for which the circuit of rounds 1..L equals that of the Z memory: every
    transversal gate before round L is diagonal (I, Z, S, S^dag: virtual-Z gates without a pulse,
    LG_BB_codes.is_diagonal). 1 if the first gate is a physical one (X, Y, H-type, ...), R for the
    memory itself."""
    p, R = parse(name), num_rounds(name)
    if p["kind"] == "m_memory":
        return 1
    if p["kind"] != "rb" or p["m"] == 0:
        return R
    L = 1
    for ops in sequence(p["m"], p["seq"])["gates_ops"]:      # gate k between rounds k + 1 and k + 2
        if not lg.is_diagonal(ops):
            break
        L += 1
    return L


def circuit(name, noise=lg.NoiseParams(), exclude=EXCLUDE):
    """Circuit of a dataset as it is decoded (X6 and Z6 left out of the detectors). exclude=()
    keeps every measured check (detection_circuit)."""
    p = parse(name)
    if p["kind"] == "rb":
        if p["m"] == 0:
            return lg.rb_circuit([], [], noise, exclude)
        r = sequence(p["m"], p["seq"])
        return lg.rb_circuit(r["gates_ops"], r["recovery_ops"], noise, exclude)
    if p["kind"] == "m_memory":
        m_mem = sequences()["m_memory"]
        return lg.m_memory_circuit(p["N"], noise, exclude, (m_mem["first_gate_ops"], m_mem["second_gate_ops"]))
    # memory: X6 is never measured, and its final parity is not used (final_checks="measured" as in
    # Exp_memory), so leaving out Z6 is the same as leaving out X6 and Z6
    return lg.memory_circuit(p["N"], p["basis"], noise, "XYZ", exclude=tuple(c for c in exclude if c != "X6"))


def detection_circuit(name, noise=lg.NoiseParams()):
    """The same experiment with every measured check in the detectors (Z6 included). For the
    memory these are exactly the detectors of Exp_memory; the other detectors are the same as in
    circuit(name)."""
    return circuit(name, noise, exclude=())


# Label check of the RB data (independent of the circuits: numpy on the raw readouts)
class RBLabelError(Exception):
    """RB raw data that do not match the sequences of rand_sequence/rb_sequences.json."""


_X_COLS = [0, 1, 2, 3, 4, 5, 6, 7]            # X0..X5 X7 X8 in the 17 columns of a round
_Z_COLS = [8, 9, 10, 11, 12, 13, 15, 16]      # Z0..Z5 Z7 Z8 (Z6 = column 14 left out, as X6)
_HZ8 = lg.HZ_FULL[[0, 1, 2, 3, 4, 5, 7, 8]].astype(np.int64)
# Margins of the label check: mean number of mismatching checks of the second-best class minus that
# of the best. The data of one sequence give 0.76-2.07 at every step (0.55 in simulations with random
# inputs) and 1.30-1.96 for the final Z checks; shots of mixed sequences give at most 0.4 per step.
LABEL_MARGIN = 0.5    # every gate step
FINAL_MARGIN = 0.3    # final Z checks after the recovery gate


def _round_values(check_readouts, R):
    """Check values y_j = m_j xor m_(j-1) of every round (shots x R x 17), check qubits not reset."""
    m = np.asarray(check_readouts, dtype=np.uint8).reshape(-1, R, lg.NUM_CHECKS)
    y = m.copy()
    y[:, 1:] ^= m[:, :-1]
    return y


def gate_class_scores(check_readouts, final_state, R):
    """Mean number of mismatching checks (8 X + 8 Z, without X6 and Z6) between round j + 1 and
    round j transformed by each class of CLASSES (array R-1 x 6), and between the 8 Z checks of the
    final data readout and the values x, z, y of the last round (dict)."""
    y = _round_values(check_readouts, R)
    xs, zs = y[:, :, _X_COLS], y[:, :, _Z_COLS]
    trans = np.zeros((R - 1, len(CLASSES)))
    for j in range(R - 1):
        vals = dict(x=xs[:, j], z=zs[:, j], y=xs[:, j] ^ zs[:, j] ^ 1)
        for k, c in enumerate(CLASSES):
            sx, sz = CLASS_SOURCES[c]
            trans[j, k] = ((vals[sx] != xs[:, j + 1]).sum(1) + (vals[sz] != zs[:, j + 1]).sum(1)).mean()
    fin = (np.asarray(final_state, dtype=np.int64) @ _HZ8.T) % 2
    last = dict(x=xs[:, -1], z=zs[:, -1], y=xs[:, -1] ^ zs[:, -1] ^ 1)
    final = {k: float((v != fin).sum(1).mean()) for k, v in last.items()}
    return trans, final


def check_rb_labels(check_readouts, final_state, seq_id, m):
    """Per sequence of length m: the gate classes and the final source read off the data versus
    those of rb_sequences.json. Returns a list of dicts (seq, rows, expected, found, margins, ok)."""
    R = m + 1
    seq_id = np.ravel(seq_id)
    rows_out = []
    for s in range(NUM_SEQ):
        r = sequence(m, s)
        sel = seq_id == s
        exp_cls = list(r["logical_classes"])
        exp_fin = CLASS_SOURCES[r["recovery_class"]][1]
        if not sel.any():
            rows_out.append(dict(seq=s, rows=0, expected=exp_cls, found=None, ok=False, reason="no rows"))
            continue
        trans, final = gate_class_scores(check_readouts[sel], final_state[sel], R)
        found = [CLASSES[int(np.argmin(t))] for t in trans]
        margins = [float(np.sort(t)[1] - t.min()) for t in trans]
        fin_found = min(final, key=final.get)
        fin_margin = float(sorted(final.values())[1] - min(final.values()))
        ok = (found == exp_cls and min(margins) >= LABEL_MARGIN and fin_found == exp_fin and fin_margin >= FINAL_MARGIN)
        rows_out.append(dict(seq=s, rows=int(sel.sum()), expected=exp_cls, found=found,
                             best_mismatch=[float(t.min()) for t in trans], margins=margins,
                             expected_final=exp_fin, found_final=fin_found, final_margin=fin_margin, ok=bool(ok)))
    return rows_out


def format_label_check(rows, m):
    bad = [r for r in rows if not r["ok"]]
    lines = [f"RB m = {m}: seq_id labels match rand_sequence/rb_sequences.json for {len(rows) - len(bad)}/{len(rows)} sequences"]
    for r in bad[:6]:
        if r.get("found") is None:
            lines.append(f"  seq {r['seq']:2d}: no rows")
        else:
            lines.append(f"  seq {r['seq']:2d}: expected {'/'.join(r['expected'])} (final Z <- {r['expected_final']}), "
                         f"data {'/'.join(r['found'])} (final Z <- {r['found_final']}), best mismatch "
                         f"{min(r['best_mismatch']):.2f}/16, smallest margin {min(r['margins']):.2f}")
    if len(bad) > 6:
        lines.append(f"  ... and {len(bad) - 6} more")
    return "\n".join(lines)


# Raw data
def rb_sequence_files(m, raw_dir=None):
    """{s: path} of the per-sequence files Exp_data/a/{m+1}cycle_m{m}_seq{s}.mat that exist."""
    folder = os.path.join(raw_dir or RAW_DIR, "a")
    out = {}
    for s in range(NUM_SEQ):
        p = os.path.join(folder, f"{m + 1}cycle_m{m}_seq{s}.mat")
        if os.path.isfile(p):
            out[s] = p
    return out


def _check_rb_files(files, m):
    """Label check of the per-sequence files of length m (raises RBLabelError)."""
    from scipy.io import loadmat

    chks, fins, sids, wrong_id = [], [], [], []
    for s, p in sorted(files.items()):
        d = loadmat(p, variable_names=["check_readouts", "final_state", "seq_id"])
        if d["check_readouts"].shape[1] != lg.NUM_CHECKS * (m + 1):
            raise RBLabelError(f"{p}: {d['check_readouts'].shape[1]} check columns for m = {m} "
                               f"(expected {lg.NUM_CHECKS * (m + 1)})")
        if "seq_id" in d and not np.all(np.ravel(d["seq_id"]) == s):
            wrong_id.append(s)
        chks.append(d["check_readouts"])
        fins.append(d["final_state"])
        sids.append(np.full(d["final_state"].shape[0], s))
    if wrong_id:
        raise RBLabelError(f"RB m = {m}: the seq_id inside the files of sequences {wrong_id} differs from the "
                           f"sequence in the file name")
    rows = [r for r in check_rb_labels(np.concatenate(chks), np.concatenate(fins), np.concatenate(sids), m)
            if r["seq"] in files]
    if not all(r["ok"] for r in rows):
        raise RBLabelError(format_label_check(rows, m) + f"\n  -> {os.path.dirname(files[min(files)])}/"
                           f"{m + 1}cycle_m{m}_seq*.mat: the shots of a file are not (only) the sequence of its "
                           f"name; ask for the sequence index of every shot")


_FILES_CACHE = {}


def check_rb_files(m, raw_dir=None, check=None):
    """The per-sequence files of length m after the label check: the seq_id inside a file, if
    present, must equal the s of its name, and the gate classes read off its shots must be those of
    sequence s. Returns {s: path}; raises RBLabelError otherwise (check=False or
    EXP_TRANSVERSAL_NO_LABEL_CHECK=1: no check). The result is kept until a file changes."""
    files = rb_sequence_files(m, raw_dir)
    if check is None:
        check = os.environ.get("EXP_TRANSVERSAL_NO_LABEL_CHECK", "") in ("", "0")
    key = (tuple((s, os.path.abspath(p), os.stat(p).st_size, os.stat(p).st_mtime_ns) for s, p in sorted(files.items())),
           bool(check))
    if key not in _FILES_CACHE:
        try:
            if check and files:
                _check_rb_files(files, m)
            _FILES_CACHE[key] = files
        except RBLabelError as exc:
            _FILES_CACHE[key] = exc
    if isinstance(_FILES_CACHE[key], RBLabelError):
        raise _FILES_CACHE[key]
    return _FILES_CACHE[key]


def rb_label_status(m_values=M_VALUES, raw_dir=None):
    """{m: "ok" | "missing" | error message} for the RB files of Exp_data/a."""
    out = {}
    for m in m_values:
        if m == 0:
            continue
        if not rb_sequence_files(m, raw_dir):
            out[m] = "missing"
            continue
        try:
            check_rb_files(m, raw_dir)
            out[m] = "ok"
        except RBLabelError as exc:
            out[m] = str(exc)
    return out


def raw_files(name, raw_dir=None):
    """Raw data files of a dataset (empty list if there are none), see the module docstring.
    RB data whose labels fail the check raise RBLabelError."""
    raw_dir = raw_dir or RAW_DIR
    p = parse(name)
    found = []
    if p["kind"] == "rb" and p["m"] > 0:
        files = check_rb_files(p["m"], raw_dir)
        found = [files[p["seq"]]] if p["seq"] in files else []
    elif p["kind"] == "m_memory":
        f = os.path.join(raw_dir, "b", f"{p['N'] + 1}cycle_merged_Z.mat")
        found = [f] if os.path.isfile(f) else []
    elif p["kind"] == "memory":
        f = os.path.join(raw_dir, "c", f"{p['N']}cycle_merged_{p['basis']}.mat")
        found = [f] if os.path.isfile(f) else []
    flat = pl.find_raw_files(raw_dir, name)
    if found and flat:
        raise SystemExit(f"{name}: raw data both in {found[0]} and in {flat[0]}; keep only one of them")
    return found or flat


def available(names, raw_dir=None, report=None):
    """The datasets of `names` that have raw data. RB data that fail the label check are left out;
    their messages are appended to `report` (a list) if given, otherwise printed once."""
    out, problems = [], {}
    for n in names:
        try:
            if raw_files(n, raw_dir):
                out.append(n)
        except RBLabelError as exc:
            problems.setdefault(str(exc), []).append(n)
    for msg, ns in problems.items():
        text = f"{len(ns)} RB datasets left out (label check failed):\n{msg}"
        if report is not None:
            report.append(text)
        else:
            print(text, flush=True)
    return out


def all_names():
    """Every dataset name that the experiments can have (for discovering raw data)."""
    return rb_names() + mmem_names() + memory_names()
