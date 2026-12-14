"""Datasets of the benchmark of Fold(H) and their circuits (../gate_benchmark.py, ../LG_BB_codes.py).
Shared by Exp_data/data_preprocess.py, decode_experiment.py, analyze_fidelity.py and
analyze_detection.py.

  fold_H_{Z|X}    input encoding a logical Z- or X-basis state b -> 1 QEC round -> Fold(H) ->
                  readout of all data qubits in the other basis; the 16 inputs of a basis form one
                  dataset

Fold(H) = Trans(H) P_tau: one length-2 walk through the check qubits of checks 0, 1, 3, 5, 7, 8,
then H on all data qubits. Trans(H) followed by the readout in the other basis equals a readout in
the input basis right after the walk, which is what the experiment does.

Raw data: Exp_data/foldh_b{b1b2b3b4}_prepZ_roX.mat and Exp_data/foldh_b{b1b2b3b4}_prepX_roZ.mat, one
file per input (format: Exp_data/README.md). The reference without the gate: ../Exp_reference
(REF_RAW_DIR, REF_RESULTS_DIR).
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import gate_benchmark as gb

GATES = ("fold_H",)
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
