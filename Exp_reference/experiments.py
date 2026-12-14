"""Datasets of the reference of the gate benchmark and their circuits (../gate_benchmark.py,
../LG_BB_codes.py). Shared by Exp_data/data_preprocess.py, decode_experiment.py,
analyze_fidelity.py and analyze_detection.py.

  ref_{Z|X}   input encoding a logical Z- or X-basis state b -> 1 QEC round -> readout of all data
              qubits in the input basis (no gate); the 16 inputs of a basis form one dataset.

Raw data: Exp_data/ref_b{b1b2b3b4}_prep{Z|X}.mat, one file per input (format: Exp_data/README.md).
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import gate_benchmark as gb

GATES = ("ref",)
BASES = gb.BASES
RAW_DIR = os.path.join(HERE, "Exp_data")
parse, circuit = gb.parse, gb.circuit


def names(gates=GATES, bases=BASES):
    return gb.names(gates, bases)


def raw_files(name, raw_dir=None):
    return gb.raw_files(name, raw_dir or RAW_DIR)


def available(names_, raw_dir=None, report=None):
    return gb.available(names_, raw_dir or RAW_DIR, report)


def all_names():
    return names()
