"""Self-test of the circuit model in LG_BB_codes.py. Run it after any change:

    python check_circuits.py            # all checks (about 1 min)
    python check_circuits.py --quick    # skip the circuit distances and most RB sequences

Checks
  1. SWAP = [H_c] CZ [H_c H_d] CZ [H_d H_c] CZ [H_c]; the Auto(x), Auto(x^2) and fold walks
     are SWAPs on Tanner edges, avoid the broken X6-L8 coupler and realize the shifts x, x^2
     and the fold tau (compared with the Stim tableau of plain SWAP gates).
  2. Logical actions of Trans(H), Trans(S), Auto(x), Auto(x^2), Fold(H) = ED Tabs. 2, 3, 4.
  3. Memory: same detector error model as Exp_memory/exp_circuit.py (N = 1..6, Z/X, XYZ/XZ) and
     the same detectors as the preprocessed experimental data Exp_memory/Exp_data/syndrome
     (skipped without the Exp_memory folder or its raw data).
  4. Noiseless runs of every experiment circuit: all detectors and observables are 0; the
     Auto/Fold benchmark with all 32 inputs of SI Sec. 2.2 gives the outputs of ED Tab. 7 (and
     with random product inputs its detectors and observables are still 0); the GHZ / Bell
     stabilizers of ED Tab. 5 are +1.
  5. Circuit distances: memory 3, Auto/Fold benchmark 3 (full SWAPs), RB 3 or 2 (2 when an
     H-type gate meets the fixed CZ schedule), M-memory 3; GHZ/Bell 1 to 3 depending on the
     readout (the preparation is not fault-tolerant).
  6. Gate noise: transversal Z rotations (I, Z, S, ZS) are virtual and noiseless, every other
     transversal gate (X, Y, XS, H, ...) is one physical layer with p_sq.
  7. Detector completeness, against the dimension of all parities of the measurement records
     that are fixed in noiseless runs: GHZ/Bell circuits have a detector for every fixed parity
     except the logical stabilizers that are not analyzed; the product-state circuits miss only
     the round-1 relations among the checks of the other basis (e.g. X0 X1 X3 X5 X7 X8 = 1 for a
     Z-basis input), left out as in Exp_memory.
"""

import argparse
import functools
import json
import os
import sys
import time

import numpy as np
import stim

import LG_BB_codes as lg

HERE = os.path.dirname(os.path.abspath(__file__))
FAILED = []


def report(tag, ok, extra=""):
    print(f"  [{'OK ' if ok else 'BAD'}] {tag} {extra}", flush=True)
    if not ok:
        FAILED.append(tag)


@functools.cache
def rb_sequences():
    with open(os.path.join(HERE, "Exp_transversal", "rand_sequence", "rb_sequences.json")) as f:
        return json.load(f)


def parse_logical(s):
    """'X1X2Z4' -> (a, c) bit tuples."""
    a, c = [0] * lg.NUM_LOGICAL, [0] * lg.NUM_LOGICAL
    for k in range(0, len(s), 2):
        (a if s[k] == "X" else c)[int(s[k + 1]) - 1] ^= 1
    return tuple(a), tuple(c)


EXPECTED = {   # ED Tabs. 2 (Trans(S): up to the sign and the Pauli frame), 3, 4
    "trans_H": dict(X1="Z2Z3Z4", X2="Z1Z4", X3="Z1", X4="Z1Z2", Z1="X3", Z2="X3X4", Z3="X1X2X4", Z4="X2X3"),
    "trans_S": dict(X1="X1Z2Z3Z4", X2="X2Z1Z4", X3="X3Z1", X4="X4Z1Z2", Z1="Z1", Z2="Z2", Z3="Z3", Z4="Z4"),
    "auto_x": dict(X1="X1X2", X2="X1", X3="X3X4", X4="X3", Z1="Z2", Z2="Z1Z2", Z3="Z4", Z4="Z3Z4"),
    "auto_x2": dict(X1="X2", X2="X1X2", X3="X4", X4="X3X4", Z1="Z1Z2", Z2="Z1", Z3="Z3Z4", Z4="Z3"),
    "fold_H": dict(X1="Z4", X2="Z2Z4", X3="Z3", X4="Z1Z2", Z1="X1X2X4", Z2="X1X2", Z3="X3", Z4="X1"),
}


def check_walks():
    print("1. SWAP decomposition and walks")
    swap_ref = stim.Circuit("SWAP 0 1").to_tableau()
    dec = stim.Circuit("H 1\nCZ 0 1\nH 1 0\nCZ 0 1\nH 0 1\nCZ 0 1\nH 1").to_tableau()
    report("SWAP(d, c) = [H_c] CZ [H_c H_d] CZ [H_d H_c] CZ [H_c]", dec == swap_ref)
    for label, steps, perm in [("Auto(x)", lg.AUTO_STEPS[1], lg.shift_permutation((1, 0))),
                               ("Auto(x^2)", lg.AUTO_STEPS[2], lg.shift_permutation((2, 0))),
                               ("fold tau", lg.FOLD_STEPS, lg.FOLD_TAU)]:
        b = lg.CircuitBuilder(lg.NOISELESS, use_x6_qubit=True)
        for st in steps:
            b._swap_layers(st)
        ops = stim.Circuit()
        for inst in b.c:
            if inst.name in ("H", "CZ"):
                ops.append(inst)
        ref = stim.Circuit()
        for st in steps:
            for d, c in st:
                ref.append("SWAP", [d, c])
        same = ops.to_tableau() == ref.to_tableau()
        edges = all(lg._is_tanner_edge(d, c) for st in steps for d, c in st)
        broken = any(frozenset(p) in lg.BROKEN_COUPLERS for st in steps for p in st)
        b2 = lg.CircuitBuilder(lg.NOISELESS, use_x6_qubit=True)
        got = b2.walk(steps, label)
        report(f"{label}: CZ+H circuit = SWAP network, Tanner edges only, no X6-L8, net permutation",
               same and edges and not broken and got == perm)


IDEAL_OUTPUTS = {   # ED Tab. 7: ideal outcomes for the Z-basis and X-basis input b = (b1, b2, b3, b4)
    ("auto_x", "Z"): lambda b: (b[0] ^ b[1], b[0], b[2] ^ b[3], b[2]),
    ("auto_x", "X"): lambda b: (b[1], b[0] ^ b[1], b[3], b[2] ^ b[3]),
    ("auto_x2", "Z"): lambda b: (b[1], b[0] ^ b[1], b[3], b[2] ^ b[3]),
    ("auto_x2", "X"): lambda b: (b[0] ^ b[1], b[0], b[2] ^ b[3], b[2]),
    ("fold_H", "Z"): lambda b: (b[3], b[1] ^ b[3], b[2], b[0] ^ b[1]),
    ("fold_H", "X"): lambda b: (b[0] ^ b[1] ^ b[3], b[0] ^ b[1], b[2], b[0]),
}


def check_logical_actions():
    print("2. Logical actions and ideal outcomes (ED Tabs. 2-4, 7)")
    for gate, table in EXPECTED.items():
        act = lg.logical_action_of_data_map(lg.gate_data_map(gate))
        ok = all(act[k] == parse_logical(v) for k, v in table.items())
        report(f"{gate}", ok)
    bits = [tuple((k >> (3 - i)) & 1 for i in range(4)) for k in range(16)]
    ok = all(tuple(int(x) for x in lg.ideal_outputs(g, basis, b)) == f(b) for (g, basis), f in IDEAL_OUTPUTS.items()
             for b in bits)
    report("ideal_outputs = ED Tab. 7 (all gates, both input bases, 16 inputs each)", ok)
    ok = all(tuple(lg.input_logical_bits(lg.BENCHMARK_INPUTS[basis][k][None, :], basis)[0]) == bits[k]
             and not lg.input_check_syndrome(lg.BENCHMARK_INPUTS[basis][k][None, :], basis).any()
             for basis in "ZX" for k in range(16))
    report("SI Sec. 2.2 inputs: encode b, all checks of the input basis +1", ok)


def check_memory():
    print("3. Memory circuit vs Exp_memory")
    exp_dir = os.path.join(HERE, "Exp_memory")
    if not os.path.isfile(os.path.join(exp_dir, "exp_circuit.py")):
        print("  (Exp_memory not found, skipped)")
        return
    sys.path.insert(0, exp_dir)
    import exp_circuit as ec

    def canon(dem):
        return sorted((round(i.args_copy()[0], 12), tuple(sorted(str(t) for t in i.targets_copy())))
                      for i in dem.flattened() if i.type == "error")

    ok = True
    for basis in "ZX":
        for dec in ("XYZ", "XZ"):
            for N in range(1, 7):
                d1 = lg.memory_circuit(N, basis, lg.NoiseParams(), dec).circuit.detector_error_model()
                d2 = ec.build_memory_circuit(N, basis, ec.NoiseParams(), dec).detector_error_model()
                ok &= d1.num_detectors == d2.num_detectors and canon(d1) == canon(d2)
    report("same DEM as exp_circuit.py (N = 1..6, Z/X, XYZ/XZ)", ok)
    data_dir = os.path.join(exp_dir, "Exp_data")
    from scipy.io import loadmat
    ok, tested = True, 0
    for basis in "ZX":
        for N in range(1, 7):
            fr = os.path.join(data_dir, f"{N}cycle_merged_{basis}.mat")
            fs = os.path.join(data_dir, "syndrome", f"{N}cycle_{basis}_syndrome.mat")
            if not (os.path.isfile(fr) and os.path.isfile(fs)):
                continue
            raw, syn = loadmat(fr), loadmat(fs)
            det, obs = lg.raw_to_detectors(lg.memory_circuit(N, basis), raw["check_readouts"], raw["final_state"],
                                           raw["initial_state"])
            ok &= np.array_equal(det, syn["detectors"]) and np.array_equal(obs, syn["logical_flip"])
            tested += 1
    if tested:
        report(f"raw data -> detectors and logical flips identical to Exp_data/syndrome ({tested} files)", ok)
    else:
        print("  (no Exp_memory raw data, comparison with Exp_data/syndrome skipped)")


def _noiseless(exp, shots, seed=1):
    raw = lg.sample_raw(exp, shots, seed)
    det, obs = lg.raw_to_detectors(exp, raw["check_readouts"], raw["final_state"], raw["initial_state"])
    return det, obs, raw


def check_noiseless(quick):
    print("4. Noiseless runs")
    nl = lg.NOISELESS
    for gate in lg.GATES:
        for basis in "ZX":
            exp = lg.gate_benchmark_circuit(gate, basis, nl)         # random inputs of SI Sec. 2.2
            det, obs, raw = _noiseless(exp, 4000)
            b = lg.input_logical_bits(raw["initial_state"], basis)
            si23 = np.array([lg.logical_input_flips(basis, x) for x in b])
            out = lg.gate_readout_basis(gate, basis)
            Lo = (lg.LZ if out == "Z" else lg.LX).astype(int)
            o = (raw["final_state"].astype(int) @ Lo.T) % 2
            t = np.array([lg.ideal_outputs(gate, basis, x) for x in b])
            n_in = len({tuple(x) for x in b})
            report(f"{gate} {basis} input: all {n_in}/16 inputs of SI Sec. 2.2, detectors/observables 0, "
                   f"outputs = ED Tab. 7", np.array_equal(raw["initial_state"], si23) and n_in == 16
                   and det.sum() == 0 and obs.sum() == 0 and np.array_equal(o, t))
            exp = lg.gate_benchmark_circuit(gate, basis, nl, sim_inputs="product")
            det, obs, raw = _noiseless(exp, 2000)
            report(f"{gate} {basis} input, random product inputs: detectors/observables 0",
                   det.sum() == 0 and obs.sum() == 0)
    seqs = rb_sequences()
    rows = [r for m in seqs["sequences"] for r in seqs["sequences"][m]]
    if quick:
        rows = rows[::10]
    bad = 0
    for r in rows:
        det, obs, _ = _noiseless(lg.rb_circuit(r["gates_ops"], r["recovery_ops"], nl), 200, r["seq_id"])
        bad += int(det.sum() + obs.sum())
    report(f"RB ({len(rows)} sequences): detectors/observables 0", bad == 0)
    bad = 0
    for N in range(6):
        det, obs, _ = _noiseless(lg.m_memory_circuit(N, nl), 200)
        bad += int(det.sum() + obs.sum())
    report("M-memory N = 0..5: detectors/observables 0", bad == 0)
    for state in lg.ENTANGLED_STATES:
        for basis in "XZ":
            exp = lg.entangled_state_circuit(state, basis, nl)
            det, obs, raw = _noiseless(exp, 2000)
            plus1 = all(((raw["final_state"][:, s].sum(axis=1)) % 2 == 0).all() for s in exp.observable_supports)
            report(f"{state} {basis} readout: detectors/observables 0, {exp.observables} = +1 (ED Tab. 5)",
                   det.sum() == 0 and obs.sum() == 0 and plus1)


def check_distances():
    print("5. Circuit distances")
    d = lg.circuit_distance
    report("memory N = 2, 3 (Z, X): d = 3",
           all(d(lg.memory_circuit(N, b).circuit) == 3 for N in (2, 3) for b in "ZX"))
    report("Auto(x), Auto(x^2), Fold(H), reference (Z, X input): d = 3",
           all(d(lg.gate_benchmark_circuit(g, b).circuit) == 3 for g in lg.GATES for b in "ZX"))
    seqs = rb_sequences()
    cliff = {c["R1"]: c["ops"] for c in seqs["cliffords"] if c["pauli"] == "I"}

    def inverse_ops(ops):
        inv = lg.clifford_tableau(ops).inverse()
        return next(c["ops"] for c in seqs["cliffords"] if lg.clifford_tableau(c["ops"]) == inv)

    single = {r1: d(lg.rb_circuit([ops], inverse_ops(ops)).circuit) for r1, ops in cliff.items()}
    report("RB with one gate (time order): d = 2 for H and (H,S), d = 3 for I, S, (S,H), (H,S,H)",
           single == {"I": 3, "H": 2, "S": 3, "H,S": 2, "S,H": 3, "H,S,H": 3}, str(single))
    dists = {d(lg.rb_circuit(r["gates_ops"], r["recovery_ops"]).circuit) for r in seqs["sequences"]["2"]}
    report("RB m = 2 sequences: d in {2, 3}", dists <= {2, 3}, str(sorted(dists)))
    report("M-memory N = 1, 2: d = 3", all(d(lg.m_memory_circuit(N).circuit) == 3 for N in (1, 2)))
    want = {("GHZ", "X"): 2, ("GHZ", "Z"): 1, ("Bell_H", "X"): 3, ("Bell_H", "Z"): 1,
            ("Bell_auto", "X"): 1, ("Bell_auto", "Z"): 2}
    got = {k: d(lg.entangled_state_circuit(*k).circuit) for k in want}
    report("GHZ / Bell (non-fault-tolerant preparation): d = 2, 1, 3, 1, 1, 2 "
           "(GHZ X, Z; Bell_H X, Z; Bell_auto X, Z)", got == want, str(list(got.values())))


def check_gate_noise():
    print("6. Gate noise of the transversal gates")
    virtual = []
    for c in rb_sequences()["cliffords"]:
        b = lg.CircuitBuilder(lg.NoiseParams())
        b.transversal(c["ops"])
        if not any(inst.name == "DEPOLARIZE1" for inst in b.c):
            virtual.append("".join(c["ops"]) or "I")
    report("of the 24 Cliffords only the Z rotations I, Z, S, ZS are noiseless virtual gates",
           sorted(virtual) == ["I", "S", "Z", "ZS"], str(sorted(virtual)))


def _left_null(A):
    """Basis of {x : x A = 0 (mod 2)} (rows)."""
    r, _, C = lg.gf2_reduce(A)
    return C[r:]


def _missing_detectors(exp, shots=3000):
    """Number of independent parities of the measurement records that are fixed in noiseless runs
    (random inputs), carry no logical information (their final-readout part has even overlap with
    the four logical operators of the other basis) and are not combinations of the detectors and
    observables of the circuit."""
    s = exp.sim_circuit.compile_sampler(seed=3).sample(shots).astype(np.uint8)
    nm = s.shape[1]
    fixed = _left_null(np.hstack([s, np.ones((shots, 1), np.uint8)]).T)[:, :nm]   # fixed parities
    conj = (lg.LZ if exp.readout_basis == "X" else lg.LX).astype(np.uint8)
    no_logical = (_left_null((fixed[:, nm - lg.N_DATA:].astype(int) @ conj.T.astype(int)) % 2)
                  .astype(int) @ fixed.astype(int)) % 2
    gen, seen, obs = [], 0, {}
    for inst in exp.circuit.flattened():
        if inst.name in ("M", "MX"):
            seen += len(inst.targets_copy())
        elif inst.name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            v = np.zeros(nm, np.uint8)
            for t in inst.targets_copy():
                v[seen + t.value] ^= 1
            if inst.name == "DETECTOR":
                gen.append(v)
            else:
                k = int(inst.gate_args_copy()[0])
                obs[k] = obs.get(k, np.zeros(nm, np.uint8)) ^ v
    gen = np.array(gen + list(obs.values()), dtype=np.uint8)
    return lg.gf2_rank(np.vstack([gen, no_logical])) - lg.gf2_rank(gen)


def check_completeness():
    print("7. Detector completeness")
    nz = lg.NOISELESS
    miss = [_missing_detectors(lg.entangled_state_circuit(st, b, nz)) for st in lg.ENTANGLED_STATES for b in "XZ"]
    report("GHZ / Bell: every fixed parity of the records without logical content is a combination of "
           "detectors", not any(miss), str(miss))
    rel = {"Z": 8 - lg.gf2_rank(lg.HX_FULL[list(lg.X_MEASURED)]), "X": 9 - lg.gf2_rank(lg.HZ_FULL)}
    miss = {(g, b): _missing_detectors(lg.gate_benchmark_circuit(g, b, nz, "product")) for g in lg.GATES for b in "ZX"}
    report(f"Auto/Fold benchmark and reference: missing only the round-1 relations among the checks of the "
           f"other basis ({rel['Z']} for Z input, {rel['X']} for X input)",
           all(v == rel[b] for (g, b), v in miss.items()), str(list(miss.values())))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="skip the circuit distances and most RB sequences")
    args = ap.parse_args()
    t0 = time.time()
    check_walks()
    check_logical_actions()
    check_memory()
    check_noiseless(args.quick)
    if not args.quick:
        check_distances()
    check_gate_noise()
    check_completeness()
    print(f"\n{'ALL CHECKS PASSED' if not FAILED else 'FAILED: ' + ', '.join(FAILED)} ({time.time() - t0:.0f} s)")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
