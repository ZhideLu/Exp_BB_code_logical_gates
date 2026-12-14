"""Datasets of the benchmark of Auto(x) and Auto(x^2) and their circuits (../gate_benchmark.py,
../LG_BB_codes.py). Shared by Exp_data/data_preprocess.py, decode_experiment.py,
analyze_fidelity.py and analyze_detection.py.

  auto_x_{Z|X}    input encoding a logical Z- or X-basis state b -> 1 QEC round -> Auto(x) ->
                  readout of all data qubits in the input basis; the 16 inputs of a basis form one
                  dataset
  auto_x2_{Z|X}   the same with Auto(x^2)

Auto(x) and Auto(x^2) are B-type length-2 walks of SWAPs (three CZ gates and Hadamards each)
between data and check qubits; they use the X6 qubit as a SWAP station.

Raw data: Exp_data/autox_b{b1b2b3b4}_prep{Z|X}.mat and Exp_data/autox2_b{b1b2b3b4}_prep{Z|X}.mat, one
file per input (format: Exp_data/README.md). The reference without the gate: ../Exp_reference
(REF_RAW_DIR, REF_RESULTS_DIR).
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import gate_benchmark as gb

GATES = ("auto_x", "auto_x2")
BASES = gb.BASES
RAW_DIR = os.path.join(HERE, "Exp_data")
REF_RAW_DIR = os.path.join(HERE, "..", "Exp_reference", "Exp_data")
REF_RESULTS_DIR = os.path.join(HERE, "..", "Exp_reference", "decoding_results")
parse, circuit = gb.parse, gb.circuit


def names(gates=GATES, bases=BASES):
    return gb.names(gates, bases)


def raw_files(name, raw_dir=None):
    return gb.raw_files(name, raw_dir or RAW_DIR)


def available(names_, raw_dir=None, report=None):
    return gb.available(names_, raw_dir or RAW_DIR, report)


def all_names():
    return names()
