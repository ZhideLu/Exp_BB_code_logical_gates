#!/usr/bin/env python3
"""Fig. 2 of the manuscript (Fig2.pdf): the [[18,4,4]] code as a logical memory.

    python3 make_fig2_memory.py [outdir]          # default outdir: figures/ of the repository

The figure is drawn by matplotlib alone and written directly as Fig2.pdf, \\textwidth wide (no margin above and below),
for \\includegraphics[width=\\textwidth] (no PowerPoint slide). It keeps the conventions of the other
figures (common.py) except the gray panel backgrounds (none here): panel letters Arial Bold 9 pt at (+4, +3),
all text Arial 9 pt. The style of a-d follows Figs. 2b and 3a,b of Wang et al., Nat. Phys. 22, 308
(2026): plots framed on four sides, the basis and the legend inside the axes.

  a, b  detection probability of every check of the preparation basis (thin dashed lines with small
        markers; Z-type checks in the Z-basis experiment a, X-type checks in the X-basis experiment b)
        and their average (Exp., thick line) in the six-cycle memory experiments, versus the QEC cycle
        t = 0..6 (t = 0: comparison with the initial state; t = 6: the final readout of the data
        qubits); Sim.: the same average for the Pauli simulation
  c, d  probability P_L that at least one logical qubit is flipped versus the number of cycles N, for
        the Z basis (c) and the X basis (d); fits 1 - P_L = B (1 - eps_L)^(4N) to N = 2..6 for the
        experiment (solid) and the Pauli simulation (dashed), eps_L of both in the legend
  e     logical error budget of eps_L averaged over the Z and X bases (one error type removed from the
        noise model at a time; CZ gate and CZ stray interaction merged into a single CZ bar) as one
        stacked column in the colors of Fig. 3c of Wang et al., drawn only when
        Exp_memory/Error_budget/error_budget_XYZ.json exists: a, b over c, d, and e spanning both rows
        on the right; otherwise a, b over c, d

Data (all in this repository):
  Exp_memory/Exp_data/syndrome/6cycle_{Z,X}_syndrome.mat   detection events of the experiment
                                                            (leakage rejected)
  Exp_memory/Exp_results/logical_error_exp_{Z,X}_XYZ.json  decoded logical errors (Relay-BP + MIP)
  Exp_memory/Pauli_simulation/Sim_data/syndrome/6cycle_{Z,X}_syndrome.mat
                                                            Pauli simulation of the experiment: raw data
                                                            with 40,000 shots per cycle, preprocessed
                                                            in the same way (Pauli_sim.py generate)
  Exp_memory/Pauli_simulation/Sim_results/logical_error_sim_{Z,X}_XYZ.json
                                                            the simulation decoded like the experiment
                                                            (Pauli_sim.py decode)
  Exp_memory/Error_budget/error_budget_XYZ.json            logical error budget, full model from Sim_results
                                                            (error_budget.py run, analyze)
The noise model is exp_circuit.NoiseParams(), the priors of the decoder; the script stops if the
experiment, the simulation and the budget were made with different priors or decoder settings.
"""
import json
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
from common import (
    C, CAP, DASH, ELW, FIGDIR, GAP, INK, LABEL_DX, LABEL_DY, LINE, LW, LW_REF, LW_THIN, MS, MUTED,
    REPO, W, X_TXT, Z_TXT, _check_plot_fonts, _check_text_sizes, mt, save_pdf_no_vmargin, setup_mpl)
from figlib import FS, text_width

import numpy as np

sys.path.insert(0, str(REPO))
import LG_BB_codes as lg

# data files
MEMORY = REPO / 'Exp_memory'
EXP_SYN = MEMORY / 'Exp_data/syndrome'
RESULTS = MEMORY / 'Exp_results'
PAULI = MEMORY / 'Pauli_simulation'
SIM_SYN = PAULI / 'Sim_data/syndrome'
SIM_RESULTS = PAULI / 'Sim_results'
BUDGET = MEMORY / 'Error_budget/error_budget_XYZ.json'

# geometry (pt)
H1 = H2 = 140.0                      # row height
ROW_SHIFT = 12.0                     # vertical compaction between top and bottom rows (pt)
MARGIN = dict(left=40.0, bottom=30.0, right=8.0, top=12.0)    # axes inside the panels of a-d
MARGIN_E = dict(left=36.0, bottom=30.0, right=36.0, top=12.0)  # axes inside the panel of e (same top, bottom)
LETTER_BASELINE = LABEL_DY + 0.905 * FS                        # panel letter: text box at +3 pt, Arial ascent
INSET = 4.0                                                    # basis label: inset from the top-left corner

# style
NX = 8                               # measured X checks (X6 is not measured)
CHECKS = {'X': slice(0, NX), 'Z': slice(NX, 17)}               # columns of the X- and Z-type checks
MARKER = {'Z': 's', 'X': 'h'}        # square (Z basis) and hexagon (X basis), as Wang et al., Fig. 2b
EDGE = {'Z': Z_TXT, 'X': X_TXT}      # darker edges of the experimental markers
SIM = '#d1800f'                      # simulation (Pauli+ simulation of Wang et al., Fig. 3a,b)
MS_EXP = MS + 1.0                    # experimental averages and P_L
MS_CHECK = 1.8                       # individual checks in a, b
SOURCES = ['CZ', '1Q', 'DD', 'idle', 'readout']               # stacked column of e, bottom to top
BUDGET_KEY = {'CZ': 'CZ', '1Q': 'single-qubit gate', 'readout': 'readout',
              'DD': 'DD', 'idle': 'idle'}                      # error types of error_budget.py
# colors of the error types in the budget, from Fig. 3c of Wang et al., Nat. Phys. 22, 308 (2026);
# all names in black, as there
BUDGET_COLORS = {'CZ': '#fffec5', '1Q': '#f2c22e', 'DD': '#4a86e8', 'idle': '#b565f2',
                 'readout': '#aff26c'}
BUDGET_NAMES = {'CZ': 'CZ', '1Q': '1Q', 'DD': 'DD', 'idle': 'Idle', 'readout': 'Readout'}
SEG_GAP = 1.0                                                  # gap between the stacked segments (pt)
WD = 130.0                                                     # width of e (pt)


# data
def detection_probabilities(syn_dir, basis, N=6):
    """(N+1) x 17 detection probabilities of a preprocessed syndrome file (NaN where a layer has no
    detector); columns X0..X5, X7, X8, Z0..Z8. Also returns the simulation metadata (None for the
    experiment)."""
    from scipy.io import loadmat
    m = loadmat(syn_dir / f'{N}cycle_{basis}_syndrome.mat')
    syn, mask = m['syndrome'].astype(float), m['syndrome_mask'].astype(bool)
    p = syn.mean(axis=0)
    p[~mask] = np.nan
    names = [str(np.ravel(s)[0]) for s in np.ravel(m['check_names'])]
    assert names == [f'X{i}' for i in (0, 1, 2, 3, 4, 5, 7, 8)] + [f'Z{i}' for i in range(9)], names
    info = json.loads(str(np.ravel(m['sim_info'])[0])) if 'sim_info' in m else None
    return p, info


def logical(basis):
    return json.loads((RESULTS / f'logical_error_exp_{basis}_XYZ.json').read_text())


def simulation(basis, exp):
    """Decoded Pauli simulation of the experiment; it must come from the priors and the decoder settings
    of the experimental results `exp`."""
    f = SIM_RESULTS / f'logical_error_sim_{basis}_XYZ.json'
    if not f.exists():
        raise SystemExit(f'{f.relative_to(REPO)} is missing: run Exp_memory/Pauli_simulation/Pauli_sim.py decode')
    s = json.loads(f.read_text())
    # resources only: processes, MIP time limit per shot (the shots stopped by it are counted in mip_timeout)
    drop = lambda d: {k: v for k, v in d.items() if k not in ('workers', 'time_limit')}
    for key in ('noise', 'relay', 'mip'):
        if drop(s[key]) != drop(exp[key]):
            raise SystemExit(f'{f.name}: {key} differs from the experiment ({s[key]} vs {exp[key]})')
    print(f'simulation ({basis} basis): {f.relative_to(REPO)}, shots {s["shots"]}')
    return s


def pct(v, e):
    """5.41(8)% style: value with two decimals and the error in units of the last digit."""
    return f'{100 * v:.2f}({max(int(round(1e4 * e)), 1)})%'


def order_budget(frac):
    """Fractions of the figure in SOURCES order (total CZ kept undivided)."""
    return {s: frac[BUDGET_KEY[s]] for s in SOURCES}


def budgets(noise):
    """Relative contributions (fractions) of the error types from Exp_memory/Error_budget/error_budget_XYZ.json
    (error_budget.py analyze), with CZ kept undivided: the logical budget of eps_L averaged over the Z
    and X bases (plotted), and for the text the budgets of the single bases, the bootstrap errors and
    the detection budget of the X- and Z-type checks. None if the budget has not been made. The budget
    must come from the priors of the experiment (`noise`) and from the current Sim_results."""
    if not BUDGET.exists():
        return None
    b = json.loads(BUDGET.read_text())
    if b['noise_full'] != noise:
        raise SystemExit(f'{BUDGET.name}: full model {b["noise_full"]} differs from the priors of the experiment '
                         f'{noise}; run Exp_memory/Error_budget/error_budget.py again')
    missing = [basis for basis in 'ZX' if basis not in b['logical']]
    if missing or 'average' not in b:
        raise SystemExit(f'{BUDGET.name} has no logical budget of the {"/".join(missing) or "averaged"} basis: '
                         'run error_budget.py run and analyze for both bases')
    for basis in 'ZX':
        f = SIM_RESULTS / f'logical_error_sim_{basis}_XYZ.json'
        if f.exists():
            s, r = json.loads(f.read_text()), b['logical'][basis]
            if [s['P_L'][s['cycles'].index(N)] for N in r['fit_cycles']] != r['P_L']['full']:
                raise SystemExit(f'{BUDGET.name}: its full model ({basis} basis) is not the current '
                                 f'{f.relative_to(REPO)}; run error_budget.py analyze again')
    avg = order_budget(b['average']['budget'])
    log = {basis: order_budget(b['logical'][basis]['budget']) for basis in 'ZX'}
    err = {basis: b['logical'][basis]['budget_err'] for basis in 'ZX'}
    err['average'] = b['average']['budget_err']
    det = {t: order_budget(d) for t, d in b.get('detection', {}).get('budget', {}).items()}
    return {'average': avg, 'logical': log, 'logical_err': err, 'detection': det}


def spread(ys, d):
    """Label positions next to ys (ascending), at least d apart and within [0, 1]."""
    out = []
    for y in ys:
        out.append(max(y, out[-1] + d) if out else max(y, 0.0))
    for i in range(len(out) - 1, -1, -1):
        out[i] = min(out[i], 1.0 if i == len(out) - 1 else out[i + 1] - d)
    return out


# panels
def frame(ax):
    """Spines on all four sides (ticks stay on the left and bottom), as in Wang et al. (2025)."""
    for side in ('top', 'right'):
        ax.spines[side].set_visible(True)


def basis_label(ax, basis):
    """'Z basis' / 'X basis' in the top-left corner inside the axes."""
    ax.annotate(f'${basis}$ basis', xy=(0, 1), xycoords='axes fraction', xytext=(INSET, -INSET),
                textcoords='offset points', ha='left', va='top', color=INK)


def plot_det(ax, basis):
    """a, b: detection probability versus the QEC cycle t = 0..6 (detection layers 1..7) of the six-cycle
    memory experiment and its simulation, for the checks of the preparation basis (Z-type checks for the
    Z basis, X-type checks for the X basis), which have detectors in all seven layers. Style of Wang et
    al., Fig. 2b: every check dashed with small markers, the average solid with large markers."""
    from matplotlib.lines import Line2D
    p, _ = detection_probabilities(EXP_SYN, basis)
    sim, info = detection_probabilities(SIM_SYN, basis)
    t = np.arange(7)                                      # QEC cycle t = detection layer - 1
    sl, mk, col = CHECKS[basis], MARKER[basis], C[basis]
    assert not np.isnan(p[:, sl]).any() and not np.isnan(sim[:, sl]).any()
    frame(ax)
    for c in range(17)[sl]:                               # every check of this type
        ax.plot(t, p[:, c], color=col, lw=LW_THIN, ls=(0, (3.0, 1.6)), marker=mk, ms=MS_CHECK, mew=0, alpha=0.55,
                zorder=1)
    ax.plot(t, p[:, sl].mean(axis=1), color=col, lw=LW, marker=mk, ms=MS_EXP, mfc=col, mec=EDGE[basis], mew=0.8,
            zorder=3)
    ax.plot(t, sim[:, sl].mean(axis=1), color=SIM, lw=LW_REF, ls=DASH, marker=mk, ms=MS_EXP, mfc='none', mec=SIM,
            mew=0.9, zorder=4)
    ax.set_xlim(-0.4, 6.4)
    ax.set_xticks([0, 2, 4, 6])
    ax.set_xticks([1, 3, 5], minor=True)
    ax.set_ylim(0.1, 0.5)
    ax.set_yticks([0.1, 0.3, 0.5])
    ax.set_xlabel(mt('QEC cycle, $t$'))
    ax.set_ylabel('Detect. prob.')
    ax.legend([Line2D([], [], ls='none', marker=mk, ms=MS_EXP, mfc=col, mec=EDGE[basis], mew=0.8),
               Line2D([], [], ls='none', marker=mk, ms=MS_EXP, mfc='none', mec=SIM, mew=0.9)],
              ['Exp.', 'Sim.'], loc='lower right', borderaxespad=0.6, handlelength=1.0)
    basis_label(ax, basis)
    return p, sim, info


def plot_budget(ax, frac, aw, ah, room):
    """e: logical error budget as one stacked column, from 0 (bottom) to 1, with SEG_GAP between the
    segments, in BUDGET_COLORS. The name of each error type is written in its segment, or to the right of
    the axes with a leader line where the segment is too thin (room: free width right of the axes, pt).
    aw, ah: size of the axes (pt), whose top and bottom are those of the axes of a and c."""
    from matplotlib.patches import Rectangle
    frame(ax)
    x0, x1 = 0.12, 0.88                                    # the column, in fractions of the axes width
    gap = SEG_GAP / ah
    segs = [(s, frac[s]) for s in SOURCES if frac[s] > 0]  # a type at zero draws nothing
    lo, thin = 0.0, []
    for k, (s, v) in enumerate(segs):
        y0 = lo + (gap / 2 if k > 0 else 0.0)
        y1 = lo + v - (gap / 2 if k < len(segs) - 1 else 0.0)
        if y1 > y0:
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color=BUDGET_COLORS[s], lw=0))
        name = BUDGET_NAMES[s]
        if v * ah >= FS + 3 and text_width(name, FS) + 6 <= (x1 - x0) * aw:
            ax.text((x0 + x1) / 2, lo + v / 2, name, ha='center', va='center_baseline', color=INK)
        else:
            thin.append((name, lo + v / 2))
        lo += v
    xl = 1.0 + 3.0 / aw                                    # names of thin segments: 3 pt right of the axes
    for (name, y), yl in zip(thin, spread([y for _, y in thin], LINE / ah)):
        ax.plot([x1 + 1.0 / aw, xl - 1.0 / aw], [y, yl], color=MUTED, lw=LW_THIN, clip_on=False)
        ax.text(xl, yl, name, ha='left', va='center_baseline', color=INK, clip_on=False)
        assert 3.0 + text_width(name, FS) <= room - 2.0, f'{name} wider than the margin of e'
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel('Logical error budget')


def plot_pl(ax, b):
    """c (Z basis), d (X basis): block logical error probability versus the number of cycles, experiment
    (filled) and Pauli simulation (open), each with its fit (solid, dashed); eps_L of both in the legend, as
    in Wang et al., Fig. 3a,b. Returns eps_L (value, error) of the experiment and of the simulation."""
    from matplotlib.lines import Line2D
    mk, col = MARKER[b], C[b]
    frame(ax)
    d = logical(b)
    N, PL, err = np.array(d['cycles'], float), np.array(d['P_L']), np.array(d['P_L_err'])
    use = np.isin(N, d['fit']['cycles_used'])
    nn = np.linspace(1, 6, 60)
    e, se, curve = lg.fit_logical_error(PL[use], N[use], nn)
    assert abs(e - d['fit']['eps_L']) < 1e-9 and abs(se - d['fit']['eps_L_err']) < 1e-9
    s = simulation(b, d)
    Ns, PLs, errs = np.array(s['cycles'], float), np.array(s['P_L']), np.array(s['P_L_err'])
    suse = np.isin(Ns, d['fit']['cycles_used'])                   # the cycles of the experimental fit
    es, ses, scurve = lg.fit_logical_error(PLs[suse], Ns[suse], nn)
    ax.plot(nn, curve, color=col, lw=LW_REF, zorder=2)
    ax.plot(nn, scurve, color=SIM, lw=LW_REF, ls=DASH, zorder=2)
    ax.errorbar(N, PL, err, fmt=mk, color=col, mfc=col, mec=EDGE[b], mew=0.8, ms=MS_EXP, elinewidth=ELW,
                capsize=CAP, zorder=3)
    ax.errorbar(Ns, PLs, errs, fmt=mk, color=SIM, mfc='none', mec=SIM, mew=0.9, ms=MS_EXP, elinewidth=ELW,
                capsize=CAP, zorder=4)
    ax.set_xlim(0.6, 6.4)
    ax.set_xticks(range(1, 7))
    ax.set_ylim(0, 0.85)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel(mt('QEC cycle, $t$'))
    ax.set_ylabel(mt(r'Logical error prob., $P_{L}(t)$'))
    ax.legend([Line2D([], [], ls='none', marker=mk, ms=MS_EXP, mfc=col, mec=EDGE[b], mew=0.8),
               Line2D([], [], ls='none', marker=mk, ms=MS_EXP, mfc='none', mec=SIM, mew=0.9)],
              [f'Exp.: {100 * e:.2f}%', f'Sim.: {100 * es:.2f}%'], loc='lower right', borderaxespad=0.6,
              handlelength=1.0)
    basis_label(ax, b)
    return (e, se), (es, ses)


def build(outdir=None):
    """Draw the figure with matplotlib and write Fig2.pdf into outdir (default figures/)."""
    setup_mpl()
    import matplotlib.pyplot as plt
    bud = budgets(logical('Z')['noise'])
    # panels (x, y, width, height, letter) in pt, origin at the top-left corner of the page:
    # a (Z), b (X) over c (Z), d (X); with the budget, e spans both rows on the right
    w = (W - 2 * GAP - WD) / 2 if bud else (W - GAP) / 2
    y2 = H1 + GAP - ROW_SHIFT
    height = y2 + H2
    boxes = [(0.0, 0.0, w, H1, 'a'), (w + GAP, 0.0, w, H1, 'b'),
             (0.0, y2, w, H2, 'c'), (w + GAP, y2, w, H2, 'd')]
    if bud:
        boxes.append((2 * w + 2 * GAP, 0.0, WD, height, 'e'))
    fig = plt.figure(figsize=(W / 72.0, height / 72.0))

    def to_fig(x, y, bw, bh):                             # pt (top-left origin) -> figure fraction
        return [x / W, 1 - (y + bh) / height, bw / W, bh / height]

    axes, size = {}, {}
    for x, y, bw, bh, letter in boxes:
        fig.text((x + LABEL_DX) / W, 1 - (y + LETTER_BASELINE) / height, letter, fontweight='bold', ha='left',
                 va='baseline', color=INK)
        m = MARGIN_E if letter == 'e' else MARGIN
        aw, ah = bw - m['left'] - m['right'], bh - m['top'] - m['bottom']
        axes[letter] = fig.add_axes(to_fig(x + m['left'], y + m['top'], aw, ah))
        size[letter] = (aw, ah)
    pZ, sZ, iZ = plot_det(axes['a'], 'Z')
    pX, sX, iX = plot_det(axes['b'], 'X')
    eps, eps_sim = {}, {}
    for lab, b in (('c', 'Z'), ('d', 'X')):
        eps[b], eps_sim[b] = plot_pl(axes[lab], b)
    if bud:
        plot_budget(axes['e'], bud['average'], *size['e'], MARGIN_E['right'])
    outdir = Path(outdir or FIGDIR)
    outdir.mkdir(parents=True, exist_ok=True)
    pdf = outdir / 'Fig2.pdf'
    _check_text_sizes(fig, 'Fig2')
    save_pdf_no_vmargin(fig, pdf)                   # no margin above and below the content
    plt.close(fig)
    _check_plot_fonts(pdf)
    # numbers quoted in the text (printed for checking)
    print('simulated syndromes:', {b: {k: i[k] for k in ('shots', 'seed', 'created')} for b, i in (('Z', iZ), ('X', iX))})
    with np.errstate(invalid='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for lab, (a, b) in (('experiment', (pZ, pX)), ('simulation', (sZ, sX))):
            print(f'{lab}: first layer', {k: round(float(np.nanmean(v[0])), 3) for k, v in (('Z', a), ('X', b))},
                  'layers 2-6:', round(float(np.nanmean(np.concatenate([a[1:6].ravel(), b[1:6].ravel()]))), 3))
    print('eps_L:', {b: pct(*v) for b, v in eps.items()})
    print('eps_L of the simulation (same fit):', {b: pct(*v) for b, v in eps_sim.items()})
    if bud:
        print('logical budget, Z and X average (%, plotted):', {s: round(100 * v, 1) for s, v in bud['average'].items()})
        for k, d in (('logical budget per basis (%, not plotted)', bud['logical']),
                     ('bootstrap errors of the logical budget (%)', bud['logical_err']),
                     ('detection budget (%, not plotted)', bud['detection'])):
            print(f'{k}:', {t: {s: round(100 * v, 1) for s, v in r.items()} for t, r in d.items()})
    else:
        print(f'no {BUDGET.relative_to(REPO)}: panel e (logical error budget) left out')
    print('wrote', pdf)
    return pdf


if __name__ == '__main__':
    build(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
