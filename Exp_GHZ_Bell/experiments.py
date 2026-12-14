"""Datasets of the logical GHZ and Bell states and their circuits (../LG_BB_codes.py). Shared by
Exp_data/data_preprocess.py, decode_experiment.py, analyze_states.py and analyze_detection.py.

  {state}_{basis}   state in GHZ, Bell_H; basis = X or Z = readout basis.
     GHZ        Trans(H)|+000>_L: GHZ state of Lq2, Lq3, Lq4 (Lq1 in |+>)
                X readout -> Xbar2Xbar3, Xbar3Xbar4;  Z readout -> Zbar2Zbar3Zbar4
     Bell_H     Trans(H)|000+>_L: Bell state of Lq1, Lq2
                X readout -> Xbar1Xbar2;  Z readout -> Zbar1Zbar2
  Protocol: fixed initial physical state -> 1 QEC round -> Trans(H) -> immediate readout of all
  data qubits.

Raw data: Exp_data/{state}_{basis}.mat, or several files Exp_data/{state}_{basis}_*.mat that are
concatenated (format: Exp_data/README.md).
"""

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import LG_BB_codes as lg
import exp_pipeline as pl

STATES = ("GHZ", "Bell_H")
BASES = ("X", "Z")
STATE_LABELS = {"GHZ": "GHZ: Trans(H)|+000>", "Bell_H": "Bell: Trans(H)|000+>"}
RAW_DIR = os.path.join(HERE, "Exp_data")


def names(states=STATES, bases=BASES):
    return [f"{s}_{b}" for s in states for b in bases]


def parse(name):
    mt = re.fullmatch(r"(GHZ|Bell_H)_([XZ])", name)
    if not mt:
        raise ValueError(f"unknown dataset name {name}")
    return dict(state=mt.group(1), readout_basis=mt.group(2))


def circuit(name, noise=lg.NoiseParams()):
    p = parse(name)
    return lg.entangled_state_circuit(p["state"], p["readout_basis"], noise)


def raw_files(name, raw_dir=None):
    return pl.find_raw_files(raw_dir or RAW_DIR, name)


def available(names_, raw_dir=None):
    return [n for n in names_ if raw_files(n, raw_dir)]


def all_names():
    return names()
