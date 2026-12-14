#!/usr/bin/env python3
"""Fig. 5 of the manuscript (Fig5.pdf): logical GHZ and Bell states.

    python3 make_fig5_entangled_states.py [outdir]        # default outdir: figures/

Single-column figure (\\columnwidth = 245.08 bp) drawn by matplotlib alone (Arial embedded):
  a  measured logical stabilizers of the logical GHZ state Trans(H)|+000>_L (decoded bars):
     X2X3, X3X4, their product X2X4 (evaluated shot by shot; enters p_X), and Z2Z3Z4
  b  the same for the logical Bell state Trans(H)|000+>_L (X1X2 and Z1Z2)
  c  horizontal fidelity bounds p_X + p_Z - 1 <= F <= min(p_X, p_Z) of the two decoded states
     (lower: right-pointing triangle, upper: left-pointing triangle); vertical dashed line: 0.5

Data
  Exp_GHZ_Bell/decoding_results/states_analysis_exp.json
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import numpy as np
from common import (
    CAP, DASH, ELW, FIGDIR, GAP, INK, LABEL_DX, LABEL_DY, LW_REF, MS, REPO,
    _check_plot_fonts, _check_text_sizes, mt, save_pdf_no_vmargin, setup_mpl,
)
from figlib import FS

STATES = REPO / 'Exp_GHZ_Bell/decoding_results/states_analysis_exp.json'

# geometry (pt)
CW = 246.0 * 72.0 / 72.27            # \columnwidth (bp)
LETTER_BASELINE = LABEL_DY + 0.905 * FS
HAB, HC = 124.0, 94.0                # row heights for (a | b) and horizontal c
ROWGAP = 6.0                         # vertical gap between rows
AB_LEFT, AB_RIGHT, B_LEFT = 48.0, 7.0, 3.0
# Axes widths of a (4 stabilizers) and b (2 stabilizers) in ratio 4.2 : 2.2 so bar widths match
AB_AXES = (CW - GAP - AB_LEFT - AB_RIGHT - B_LEFT - AB_RIGHT) * 4.2 / 6.4
WAP = AB_LEFT + AB_AXES + AB_RIGHT
WBP = CW - GAP - WAP

# style
DECODED = '#2e86c1'
STATE_TITLES = {'GHZ': 'Logical GHZ state', 'Bell_H': 'Logical Bell state'}
STATE_TICKS = {'GHZ': 'GHZ', 'Bell_H': 'Bell'}


def frame(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(True)


def product_name(nm):
    """Name of a product of same-type Pauli operators: 'X2X3*X3X4' -> 'X2X4'."""
    count = {}
    for factor in nm.split('*'):
        for i in range(0, len(factor), 2):
            count[factor[i:i + 2]] = count.get(factor[i:i + 2], 0) + 1
    return ''.join(sorted((f for f, c in count.items() if c % 2), key=lambda f: int(f[1])))


def plot_stabilizers(ax, d, state, ylabel):
    dec = d['decoded']
    names, vals, errs = [], [], []
    for basis in ('X', 'Z'):
        for nm, (v, e) in dec[f'stabilizers_{basis}'].items():
            names.append(product_name(nm) if '*' in nm else nm)
            vals.append(v)
            errs.append(e)
    frame(ax)
    x = np.arange(len(names))
    bw = 0.6
    ax.bar(x, vals, bw, yerr=errs, color=DECODED, capsize=CAP, error_kw=dict(lw=ELW, capthick=ELW), zorder=2)
    labels = [mt('$' + ''.join(rf'\bar{{{nm[i]}}}_{nm[i + 1]}' for i in range(0, len(nm), 2)) + '$')
              for nm in names]
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.tick_params(axis='x', length=0)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title(STATE_TITLES[state], pad=4.0, color=INK)
    if ylabel:
        ax.set_ylabel('Measured logical\nstabilizer')
    else:
        ax.tick_params(axis='y', labelleft=False)


def plot_fidelity(ax, states):
    from matplotlib.lines import Line2D
    frame(ax)
    # GHZ on top (y = 1), Bell below (y = 0) to match reading order of panels a and b
    rows = [('GHZ', 1.0), ('Bell_H', 0.0)]
    ms = MS + 0.5
    for st, y in rows:
        d = states[st]['decoded']
        fl, fu = d['F_lower'], d['F_upper']
        bar = ax.hlines(y, fl, fu, color=DECODED, lw=3.0, alpha=0.35, zorder=1)
        bar.set_capstyle('butt')
        ax.errorbar(fl, y, xerr=d['F_lower_err'], fmt='>', color=DECODED, ms=ms, capsize=CAP, lw=ELW,
                    capthick=ELW, zorder=3)
        ax.errorbar(fu, y, xerr=d['F_upper_err'], fmt='<', color=DECODED, ms=ms, capsize=CAP, lw=ELW,
                    capthick=ELW, zorder=3)
        ax.text(fu + 0.022, y, f'{100 * fl:.1f}\u2013{100 * fu:.1f}%', va='center', ha='left', color=INK)
    ax.axvline(0.5, color=INK, ls=DASH, lw=LW_REF, zorder=0)
    ax.set_yticks([y for _, y in rows])
    ax.set_yticklabels([STATE_TICKS[st] for st, _ in rows])
    ax.set_ylim(-0.55, 1.55)
    ax.set_xlim(0.4, 1.0)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel('Logical state fidelity')
    ax.legend([Line2D([], [], color=DECODED, marker='>', ls='none', ms=ms),
               Line2D([], [], color=DECODED, marker='<', ls='none', ms=ms)],
              ['Lower bound', 'Upper bound'],
              loc='lower center', bbox_to_anchor=(0.5, 1.04), ncol=2,
              borderaxespad=0.0, handlelength=1.0, handletextpad=0.3, columnspacing=1.2)


def build(outdir=None):
    setup_mpl()
    import matplotlib.pyplot as plt
    from matplotlib import _mathtext_data
    _mathtext_data.tex2uni['combiningoverline'] = 0x02C9
    states = json.loads(STATES.read_text())['states']

    yc = HAB + ROWGAP
    height = yc + HC
    boxes = [
        (0.0, 0.0, WAP, HAB, 'a', (AB_LEFT, 20.0, AB_RIGHT, 24.0)),
        (WAP + GAP, 0.0, WBP, HAB, 'b', (B_LEFT, 20.0, AB_RIGHT, 24.0)),
        (0.0, yc, CW, HC, 'c', (AB_LEFT, 28.0, AB_RIGHT, 18.0)),
    ]
    fig = plt.figure(figsize=(CW / 72.0, height / 72.0))
    axes = {}
    for x, y, bw, bh, letter, (ml, mb, mr, mtop) in boxes:
        lx = x + LABEL_DX if letter != 'b' else x - 1.0
        fig.text(lx / CW, 1 - (y + LETTER_BASELINE) / height, letter, fontweight='bold', ha='left',
                 va='baseline', color=INK)
        axes[letter] = fig.add_axes([(x + ml) / CW, 1 - (y + bh - mb) / height, (bw - ml - mr) / CW,
                                     (bh - mb - mtop) / height])

    plot_stabilizers(axes['a'], states['GHZ'], 'GHZ', ylabel=True)
    plot_stabilizers(axes['b'], states['Bell_H'], 'Bell_H', ylabel=False)
    plot_fidelity(axes['c'], states)

    outdir = Path(outdir or FIGDIR)
    outdir.mkdir(parents=True, exist_ok=True)
    pdf = outdir / 'Fig5.pdf'
    _check_text_sizes(fig, 'Fig5')
    save_pdf_no_vmargin(fig, pdf)
    plt.close(fig)
    _check_plot_fonts(pdf)
    for st, d in states.items():
        print(st, (round(d['decoded']['F_lower'], 4), round(d['decoded']['F_upper'], 4)))
    print('wrote', pdf)
    return pdf


if __name__ == '__main__':
    build(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
