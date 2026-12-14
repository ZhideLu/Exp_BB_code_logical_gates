"""
Random sequences for transversal-gate RB on the [[18,4,4]] BB code (shared by experiment and simulation).

Protocol (Methods: Benchmarking of transversal logical gates; circuits: LG_BB_codes.rb_circuit):
  prepare |0000>_L -> 1 QEC cycle -> m x [transversal gate g_k + 1 QEC cycle] -> recovery gate -> Z readout
  (no QEC cycle after the recovery gate; m + 1 QEC cycles in total).

Conventions
  * A transversal gate applies the same single-qubit Clifford to all 18 data qubits.
  * Each single-qubit Clifford is written as a list of elementary gates in TIME ORDER (first element acts first),
    drawn from {X, Y, Z, H, S}. This is the input format of LG_BB_codes.rb_circuit(gates, recovery).
    In the CSV files a gate is written as one compact string, e.g. "ZSH" = Z, then S, then H; "I" = identity.
  * The 24 Cliffords are [P] + R1 with P in {I, X, Y, Z} (applied first) and R1 one of the six
    time-ordered lists I, [H], [S], [H,S], [S,H], [H,S,H] (the six logical operations).
  * Each g_k is drawn uniformly from the 24 Cliffords; for every m, 25 sequences are drawn and the first 20 kept
    (the list once had 25 per m; drawing 25 keeps the random stream, so the 20 kept are unchanged).
  * The recovery gate is the exact inverse of g_m ... g_1 (as a physical single-qubit Clifford, up to a global phase),
    so the ideal readout of all four logical qubits is 0.
  * All QEC cycles use the fixed CZ schedule of Table S1.

Run:  python generate_sequences.py      (deterministic: fixed seed)
Requirements: numpy, stim
"""
import csv, json, os
import numpy as np
import stim

SEED = 20261019
M_VALUES = [1, 2, 3, 4, 5]
N_DRAW = 25        # sequences drawn per m
N_SEQ = 20         # sequences kept per m (the first N_SEQ)
HERE = os.path.dirname(os.path.abspath(__file__))

R1 = {"I": [], "H": ["H"], "S": ["S"], "H,S": ["H", "S"], "S,H": ["S", "H"], "H,S,H": ["H", "S", "H"]}
PAULIS = ["I", "X", "Y", "Z"]


def tableau(ops):
    t = stim.Tableau(1)
    for o in ops:
        t = t.then(stim.Tableau.from_named_gate(o))
    return t


def unitary(ops):
    U = tableau(ops).to_unitary_matrix(endian="little")
    k = np.flatnonzero(np.abs(U.ravel()) > 1e-9)[0]
    U = U * np.exp(-1j * np.angle(U.ravel()[k]))          # fix the global phase
    return [[[round(float(z.real), 6), round(float(z.imag), 6)] for z in row] for row in U]


CLIFFORDS = []
for r1name, r1 in R1.items():
    for p in PAULIS:
        ops = ([] if p == "I" else [p]) + r1
        t = tableau(ops)
        CLIFFORDS.append(dict(id=f"C{len(CLIFFORDS):02d}", ops=ops, pauli=p, R1=r1name,
                              X_to=str(t.x_output(0)), Z_to=str(t.z_output(0)),
                              unitary=unitary(ops)))
BY_TAB = {str(tableau(c["ops"])): c for c in CLIFFORDS}
assert len(BY_TAB) == 24, "the 24 Cliffords must be distinct"


def find(t):
    return BY_TAB[str(t)]


def ops_str(ops):
    """one gate as a compact string in time order, e.g. ['Z', 'S', 'H'] -> 'ZSH'; identity -> 'I'"""
    return "".join(ops) if ops else "I"


rng = np.random.default_rng(SEED)
sequences = {}
for m in M_VALUES:
    rows = []
    for j in range(N_DRAW):
        gates = [CLIFFORDS[k] for k in rng.integers(0, 24, size=m)]
        total = stim.Tableau(1)
        for g in gates:
            total = total.then(tableau(g["ops"]))
        rec = find(total.inverse())
        check = total.then(tableau(rec["ops"]))
        assert check == stim.Tableau(1), "recovery must undo the sequence exactly"
        rows.append(dict(seq_id=j, gates=[g["id"] for g in gates], gates_ops=[g["ops"] for g in gates],
                         logical_classes=[g["R1"] for g in gates],
                         recovery=rec["id"], recovery_ops=rec["ops"], recovery_class=rec["R1"]))
    sequences[str(m)] = rows[:N_SEQ]

hsh = find(tableau(["H", "S", "H"]))
hsh_inv = find(tableau(hsh["ops"]).inverse())
m_memory = dict(first_gate=hsh["id"], first_gate_ops=hsh["ops"],
                second_gate=hsh_inv["id"], second_gate_ops=hsh_inv["ops"],
                note="HSH = sqrt(X) on every data qubit; the second gate is its exact inverse. "
                     "No QEC cycle after the second gate.")

counts = {c["id"]: 0 for c in CLIFFORDS}
for rows in sequences.values():
    for r in rows:
        for gid in r["gates"]:
            counts[gid] += 1

meta = dict(code="[[18,4,4]] BB", seed=SEED, m_values=M_VALUES, sequences_per_m=N_SEQ,
            protocol="prep |0000>_L -> QEC -> m x [g_k + QEC] -> recovery -> Z readout (no QEC after recovery)",
            gate_convention="ops are elementary single-qubit gates in time order (first acts first), "
                            "applied identically to all 18 data qubits; [] = identity",
            recovery="exact inverse of g_m...g_1 (physical single-qubit Clifford up to global phase)",
            schedule="fixed CZ schedule of Table S1 in every QEC cycle",
            unitary_format="2x2 matrix, entries [real, imag], global phase fixed")
with open(os.path.join(HERE, "rb_sequences.json"), "w") as f:
    json.dump(dict(meta=meta, cliffords=CLIFFORDS, sequences=sequences, m_memory=m_memory,
                   gate_usage_counts=counts), f, indent=1)

with open(os.path.join(HERE, "rb_sequences.csv"), "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["m", "seq_id", "gates", "gates_ops (time order; gates separated by |)", "recovery",
                "recovery_ops"])
    for m, rows in sequences.items():
        for r in rows:
            w.writerow([m, r["seq_id"], " ".join(r["gates"]),
                        " | ".join(ops_str(o) for o in r["gates_ops"]),
                        r["recovery"], ops_str(r["recovery_ops"])])

with open(os.path.join(HERE, "cliffords.csv"), "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["id", "ops (time order)", "X ->", "Z ->", "logical class (R1)"])
    for c in CLIFFORDS:
        w.writerow([c["id"], ops_str(c["ops"]), c["X_to"], c["Z_to"], c["R1"]])

print("wrote rb_sequences.json, rb_sequences.csv, cliffords.csv")
print("gate usage over all sequences (expected", sum(counts.values()) / 24, "each):", counts)
print("M-memory gates:", m_memory)
