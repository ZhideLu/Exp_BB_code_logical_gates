"""Shared style and helpers for the main-text figures of the [[18,4,4]] BB-code manuscript, drawn
as PowerPoint slides.

Every figure is one slide exactly \\textwidth wide (revtex4-2, aps, prl, twocolumn, 10 pt:
510 TeX pt = 508.09 bp), so \\includegraphics[width=\\textwidth] places it at scale 1 and all
sizes are final:

* text: Arial 9 pt (FS); sub/superscripts 6.3 pt (SUB_FS); panel letters Arial Bold 9 pt at
  (x + 4, y + 3) of their panel; nothing smaller;
* panels: light-gray backgrounds (#F7F7F7) separated by 4 pt white gaps; backgrounds on the
  slide boundary overshoot it by 1 pt, so the PDF has no white margin;
* data plots: matplotlib with the same fonts (``new_plot``/``save_plot``), inserted at scale 1
  with ``place_plot`` (PowerPoint shows an SVG, the exported PDF gets matplotlib's own vector
  PDF); schematic elements are native PowerPoint shapes (figlib.py).

Semantic colors (the same object has the same color and shape in every figure):
  X type (checks, operators, X-basis data)  red     Z type  green     mixed / Y  violet
  data register L  blue circle   data register R  amber circle   X check  red square
  Z check  green square          error sources (Figs. 1c, 2e): CZ, CZ stray, 1Q, readout, DD, idle
"""
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent          # figures/scripts
FIGDIR = HERE.parent                            # figures/  (output: fig*.pptx, .pdf)
REPO = HERE.parents[1]                          # Exp_logical_gates_BB_codes/
sys.path.insert(0, str(HERE))
from figlib import FS, font_path, text_width

# geometry (pt)
TEXTWIDTH = 510.0 * 72.0 / 72.27     # \textwidth = 510 TeX pt = 508.0946 bp
W = TEXTWIDTH
GAP = 4.0                            # white gap between panels
BLEED = 1.0                          # backgrounds overshoot the slide edge (clipped by the page)
SUBSZ = 1.05 * FS                    # run size of sub/superscripts: PowerPoint draws them at 2/3 -> SUB_FS
SUB_FS = SUBSZ * 2.0 / 3.0           # sub/superscript size (6.3 pt; 0.7 FS as in LaTeX)
LABEL_DX, LABEL_DY = 4.0, 3.0        # panel letter offset from the panel corner
TOP = 20.0                           # room for the panel letter above a plot
LINE = 12.0                          # line pitch of 9-pt text (pt)

# colors
INK, MUTED, PANEL, WHITE = '#1a1a1a', '#4d4d4d', '#F7F7F7', '#ffffff'
X_EDGE, X_FACE, X_TXT = '#e34948', '#f9d9d9', '#c62f2f'
Z_EDGE, Z_FACE, Z_TXT = '#1baf7a', '#d4f0e5', '#11805a'
Y_EDGE, Y_FACE, Y_TXT = '#4a3aa7', '#e4e1f5', '#4a3aa7'          # mixed (Y-type) operators
L_EDGE, L_FACE, L_TXT = '#2a78d6', '#e4eefb', '#1f5fae'          # data register L
R_EDGE, R_FACE, R_TXT = '#eda100', '#fff3d6', '#8a5e00'          # data register R
NN_COUPLER, LR_COUPLER = '#4d4d4d', '#9a8fd4'                    # nearest-neighbor / long-range couplers
GREY, LIGHT_GREY = '#8c8c8c', '#d9dde3'
DATA_FACE, DATA_EDGE = '#aab2bb', '#6d7782'
QEC_FACE, QEC_EDGE = '#e4eefb', '#2a78d6'                        # QEC cycles in protocol diagrams
# error sources of the noise model (Fig. 1c, Fig. 2e); stray: CZ stray interaction, DD: data qubits between rounds
SRC = {'CZ': '#2a78d6', 'stray': '#123e73', '1Q': '#8fb9ee', 'idle': '#aab2bb', 'DD': '#5f6b77', 'readout': '#eda100'}
SRC_NAMES = {'CZ': 'CZ', 'stray': 'CZ stray', '1Q': '1Q', 'idle': 'idle', 'DD': 'DD', 'readout': 'readout'}

KIND = {   # qubit glyphs: shape, face, edge, text color
    'L': ('circle', L_FACE, L_EDGE, L_TXT), 'R': ('circle', R_FACE, R_EDGE, R_TXT),
    'X': ('square', X_FACE, X_EDGE, X_TXT), 'Z': ('square', Z_FACE, Z_EDGE, Z_TXT),
}
# semantic colors of the matplotlib plots
C = {'X': X_EDGE, 'Z': Z_EDGE, 'Y': Y_EDGE, 'L': L_EDGE, 'R': R_EDGE, 'ink': INK, 'muted': MUTED,
     'grey': GREY, 'Xface': X_FACE, 'Zface': Z_FACE, 'Yface': Y_FACE}


# text runs
def T(text, **st):
    return (text, st)


def B(text, **st):                    # bold
    return (text, dict(st, b=True))


def I(text, **st):                    # italic (mathematical variable)
    return (text, dict(st, i=True))


def BAR(ch, **st):                    # overlined italic capital (logical operator), U+0305
    return (ch + '\u0305', dict(st, i=True))


def SUB(text, **st):
    return (text, dict({'sz': SUBSZ}, **st, sub=True))


def SUP(text, **st):
    return (text, dict({'sz': SUBSZ}, **st, sup=True))


def AU(text, **st):
    """Characters that Arial lacks (e.g. \u2297 \u2208 \u2245) from Arial Unicode MS."""
    return (text, dict(st, font='Arial Unicode MS'))


def KET(inner, sub=None, **st):
    """|inner>  (inner: str or list of runs, upright; the right angle bracket U+232A comes from
    Arial Unicode MS, which Arial lacks), optionally with a subscript such as 'L'."""
    inner_runs = [(inner, dict(st))] if isinstance(inner, str) else list(inner)
    runs = [('|', dict(st))] + inner_runs + [('\u232a', dict(st, font='Arial Unicode MS'))]
    if sub:
        runs.append(SUB(sub, **st))
    return runs


def LQ(i, **st):
    """Lq_i (logical qubit i, as \\Lq{i} of the manuscript)."""
    return [T('Lq', **st), SUB(str(i), **st)]


def OPR(name, *arg, **st):
    """Operation such as Trans(H), Auto(x^2), Fold(H): name upright, argument runs inside ()."""
    return [T(name + '(', **st)] + [r for a in arg for r in (a if isinstance(a, list) else [a])] + [T(')', **st)]


def runs_width(runs, size=FS):
    """Approximate advance width (pt) of a list of runs (sub/superscripts at SUB_FS)."""
    w = 0.0
    for txt, st in runs:
        sz = SUB_FS if (st.get('sub') or st.get('sup')) else st.get('sz', size)
        style = ('b' if st.get('b') else '') + ('i' if st.get('i') else '') or 'r'
        for ch in txt:
            if ch == '\u0305':
                continue
            try:
                w += text_width(ch, sz, style)
            except KeyError:                 # glyph not in Arial (Arial Unicode MS): ~0.6 em
                w += 0.6 * sz
    return w


# panels
def panel_background(fig, x, y, w, h, name='panel background'):
    """Gray panel; edges lying on the slide boundary overshoot it by BLEED (no white hairline)."""
    x0 = x - BLEED if x <= 0.01 else x
    y0 = y - BLEED if y <= 0.01 else y
    x1 = x + w + BLEED if x + w >= fig.W - 0.01 else x + w
    y1 = y + h + BLEED if y + h >= fig.H - 0.01 else y + h
    return fig.rect(x0, y0, x1 - x0, y1 - y0, fill=PANEL, name=name)


def label(fig, x, y, text):
    """Panel letter (Arial Bold, FS) with its text box at (x, y)."""
    fig.text(x, y, 12, 12, [T(text, b=True)], name=f'panel label {text}')


def panel(fig, x, y, w, h, letter):
    """Gray panel with its letter at the top-left corner."""
    panel_background(fig, x, y, w, h, name=f'panel {letter} background')
    label(fig, x + LABEL_DX, y + LABEL_DY, letter)


# pictograms
def qubit(fig, cx, cy, kind, text=None, size=12.0, lw=0.9, name=None):
    """Qubit glyph centered at (cx, cy): data qubits ('L', 'R') are circles, check qubits ('X', 'Z')
    squares with rounded corners; optional label (e.g. its index) inside, FS, in the dark color."""
    shape, face, edge, tcol = KIND[kind]
    fig.begin_group(name or f'qubit {kind}{text if text is not None else ""}')
    if shape == 'circle':
        fig.circle(cx, cy, size / 2, fill=face, line=edge, lw=lw, name='glyph')
    else:
        s = size * 0.92
        fig.rect(cx - s / 2, cy - s / 2, s, s, fill=face, line=edge, lw=lw, r=1.6, name='glyph')
    if text is not None:
        tw = max(text_width(str(text), FS) + 8, size + 6)
        fig.text(cx - tw / 2, cy - FS * 0.62, tw, FS * 1.2, [T(str(text), c=tcol)], align='c', name='index')
    fig.end_group()


def bezier_point(p, t):
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = p
    u = 1 - t
    return (u ** 3 * x0 + 3 * u * u * t * x1 + 3 * u * t * t * x2 + t ** 3 * x3,
            u ** 3 * y0 + 3 * u * u * t * y1 + 3 * u * t * t * y2 + t ** 3 * y3)


def bezier_split(p, t):
    """Left part [0, t] of a cubic Bezier (de Casteljau)."""
    lerp = lambda a, b: (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
    p01, p12, p23 = lerp(p[0], p[1]), lerp(p[1], p[2]), lerp(p[2], p[3])
    p012, p123 = lerp(p01, p12), lerp(p12, p23)
    return [p[0], p01, p012, lerp(p012, p123)]


def curved_arrow(fig, x1, y1, x2, y2, bend=0.25, color=INK, lw=0.75, head_len=4.5, head_w=3.6, name='arrow'):
    """Arrow along a symmetric cubic Bezier from (x1, y1) to (x2, y2), bulging to the left of the
    direction of travel by bend x length (negative: to the right); filled triangular head at the
    end."""
    L = math.hypot(x2 - x1, y2 - y1)
    nx, ny = (y2 - y1) / L, -(x2 - x1) / L             # left normal (y axis points down)
    d = bend * L
    p = [(x1, y1), (x1 + (x2 - x1) / 3 + nx * d, y1 + (y2 - y1) / 3 + ny * d),
         (x1 + 2 * (x2 - x1) / 3 + nx * d, y1 + 2 * (y2 - y1) / 3 + ny * d), (x2, y2)]
    # cut the curve where it enters the head
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        bx, by = bezier_point(p, mid)
        if math.hypot(x2 - bx, y2 - by) > head_len * 0.8:
            lo = mid
        else:
            hi = mid
    q = bezier_split(p, lo)
    g = fig.begin_group(name)
    fig.path([[('M',) + q[0], ('C',) + q[1] + q[2] + q[3]]], line=color, lw=lw, name='shaft')
    tx, ty = x2 - q[3][0], y2 - q[3][1]
    fig.head(x2, y2, math.degrees(math.atan2(ty, tx)), color, head_len, head_w)
    fig.end_group()
    return g


def box(fig, x, y, w, h, runs=None, fill=WHITE, line=INK, lw=0.75, r=2.5, color=INK, name='box'):
    """Rounded box with centered text (runs: list of runs, or list of paragraphs)."""
    fig.begin_group(name)
    fig.rect(x, y, w, h, fill=fill, line=line, lw=lw, r=r, name='frame')
    if runs is not None:
        fig.text(x - 4, y, w + 8, h, runs, align='c', anchor='m', color=color, name='text')
    fig.end_group()


# logical circuits
def circuit(fig, x0, ys, ops, pitch=14.0, lw=0.75, ext=(5.0, 5.0), gate=11.0, name='circuit', color=INK):
    """Logical circuit drawn with native shapes.  ys: y of the wires (top to bottom); ops: list of
    columns, each a list of gates (kind, q...) with 0-based wire indices:
      ('CX', c, t)  CNOT          ('CZ', a, b)  CZ          ('SWAP', a, b)  SWAP
      ('H', q), ('S', q), ('Z', q), ...  single-qubit gate box with the italic letter
    Column j is centered at x0 + (j + 0.5) * pitch; the wires run from x0 - ext[0] to
    x0 + ncol * pitch + ext[1].  Returns the x of the right end of the wires."""
    ncol = len(ops)
    xa, xb = x0 - ext[0], x0 + ncol * pitch + ext[1]
    fig.begin_group(name)
    fig.begin_group('wires')
    for k, y in enumerate(ys):
        fig.line(xa, y, xb, y, color=color, lw=lw, name=f'wire {k + 1}')
    fig.end_group()
    rd, rt, sx = 1.9, 4.3, 2.9                 # control dot, target circle, half size of the swap cross
    for j, col in enumerate(ops):
        x = x0 + (j + 0.5) * pitch
        for g in col:
            kind, qs = g[0], g[1:]
            if kind == 'CX':
                c, t = qs
                fig.begin_group(f'CNOT {c + 1}->{t + 1}')
                yc, yt = ys[c], ys[t]
                sgn = 1 if yt > yc else -1
                fig.line(x, yc, x, yt + sgn * rt, color=color, lw=lw, name='stem')
                fig.circle(x, yc, rd, fill=color, name='control')
                fig.circle(x, yt, rt, fill=WHITE, line=color, lw=lw, name='target')
                fig.line(x - rt, yt, x + rt, yt, color=color, lw=lw, name='plus')
                fig.line(x, yt - rt, x, yt + rt, color=color, lw=lw, name='plus')
                fig.end_group()
            elif kind == 'CZ':
                a, b = qs
                fig.begin_group(f'CZ {a + 1}-{b + 1}')
                fig.line(x, ys[a], x, ys[b], color=color, lw=lw, name='stem')
                fig.circle(x, ys[a], rd, fill=color, name='dot')
                fig.circle(x, ys[b], rd, fill=color, name='dot')
                fig.end_group()
            elif kind == 'SWAP':
                a, b = qs
                fig.begin_group(f'SWAP {a + 1}-{b + 1}')
                fig.line(x, ys[a], x, ys[b], color=color, lw=lw, name='stem')
                for y in (ys[a], ys[b]):
                    fig.line(x - sx, y - sx, x + sx, y + sx, color=color, lw=lw * 1.15, name='cross')
                    fig.line(x - sx, y + sx, x + sx, y - sx, color=color, lw=lw * 1.15, name='cross')
                fig.end_group()
            else:
                q = qs[0]
                fig.begin_group(f'{kind} on {q + 1}')
                fig.rect(x - gate / 2, ys[q] - gate / 2, gate, gate, fill=WHITE, line=color, lw=lw, name='box')
                fig.text(x - gate, ys[q] - FS * 0.62, 2 * gate, FS * 1.2, [I(kind)], align='c', color=color,
                         name='gate')
                fig.end_group()
    fig.end_group()
    return xb


# protocol diagrams
def flow(fig, x0, yc, items, h=17.0, gap=9.0, lw=0.75, head_len=3.6, head_w=3.0, name='flow'):
    """Row of boxes joined by arrows (protocol of Fig. 3a).  items: list of dicts with
    keys runs (list of runs), w (box width, pt), and optionally fill, line, color, r.  Boxes are
    vertically centered on yc; returns the list of (x_left, x_right) of the boxes."""
    xs = []
    x = x0
    fig.begin_group(name)
    for k, it in enumerate(items):
        w = it['w']
        box(fig, x, yc - h / 2, w, h, it.get('runs'), fill=it.get('fill', WHITE), line=it.get('line', INK),
            lw=lw, r=it.get('r', 2.5), color=it.get('color', INK), name=it.get('name', f'step {k + 1}'))
        xs.append((x, x + w))
        if k < len(items) - 1:
            fig.arrow(x + w + 1.0, yc, x + w + gap - 1.0, yc, color=INK, lw=lw, head_len=head_len, head_w=head_w,
                      name='arrow')
        x += w + gap
    fig.end_group()
    return xs


STEP = {   # box styles of the protocol diagrams
    'state': dict(fill=WHITE, line=INK),
    'qec': dict(fill=QEC_FACE, line=QEC_EDGE),
    'gate': dict(fill='#fff3d6', line=R_EDGE),
    'readZ': dict(fill=Z_FACE, line=Z_EDGE),
    'readX': dict(fill=X_FACE, line=X_EDGE),
    'read': dict(fill='#eceef1', line=DATA_EDGE),
}

# plot conventions
MS = 4.0                 # marker size (pt)
LW = 1.25                # data and fit lines
LW_REF = 1.0             # reference / simulation lines
LW_THIN = 0.5            # individual traces
ELW = 0.75               # error bars
CAP = 1.5                # error-bar caps
DASH = (0, (3.5, 2.0))   # dashed lines of the plots (simulations, references, thresholds)
# logical parities Zbar_S colored by the number of logical qubits in S (Fig. 3)
WEIGHT = {1: '#8ab6ec', 2: '#3d84da', 3: '#1f5fae', 4: '#14325c'}


# matplotlib plots
_MPL_READY = False


def setup_mpl():
    """matplotlib style of the data plots: Arial FS (sub/superscripts 0.7 FS), thin axes.

    Formulas ($...$) use Arial through the custom mathtext font set.  Symbols that Arial lacks
    are taken from Computer Modern or STIX, which must not appear in the figures, so do not use
    \\langle, \\rangle, \\otimes, \\in, \\top, \\cdots or \\sqrt in plot labels (write
    ^{\\mathrm{T}}, the character \u221a, ... instead; a label that needs angle brackets is drawn as a
    native text box on the slide).  A plain-text label (a string without $...$) falls back to Arial
    Unicode MS for characters that Arial lacks; inside a string with $...$ there is no fallback."""
    global _MPL_READY
    import matplotlib as mpl
    mpl.use('Agg')
    from matplotlib import font_manager as fm
    if not _MPL_READY:
        for st in ('r', 'b', 'i', 'bi', 'uni'):         # 'uni': Arial Unicode MS, fallback for plain text
            try:
                fm.fontManager.addfont(font_path(st))
            except FileNotFoundError:
                pass
    mpl.rcParams.update({
        'font.family': ['Arial', 'Arial Unicode MS'], 'font.size': FS, 'axes.labelsize': FS, 'axes.titlesize': FS,
        'xtick.labelsize': FS, 'ytick.labelsize': FS, 'legend.fontsize': FS, 'legend.title_fontsize': FS,
        'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic',
        'mathtext.bf': 'Arial:bold', 'mathtext.sf': 'Arial', 'mathtext.cal': 'Arial:italic',
        'mathtext.default': 'it',
        'svg.fonttype': 'none', 'svg.hashsalt': 'bb-logical-gates', 'pdf.fonttype': 42,
        'axes.linewidth': 0.75, 'axes.edgecolor': '#333333', 'axes.labelcolor': INK,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.labelpad': 3.0,
        'axes.facecolor': 'none', 'figure.facecolor': 'none', 'savefig.facecolor': 'none',
        'xtick.color': '#333333', 'ytick.color': '#333333', 'xtick.labelcolor': INK, 'ytick.labelcolor': INK,
        'xtick.major.width': 0.75, 'ytick.major.width': 0.75, 'xtick.minor.width': 0.6,
        'ytick.minor.width': 0.6, 'xtick.major.size': 3.0, 'ytick.major.size': 3.0,
        'xtick.minor.size': 1.8, 'ytick.minor.size': 1.8, 'xtick.major.pad': 2.5, 'ytick.major.pad': 2.5,
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'lines.linewidth': 1.25, 'lines.markersize': 4.5, 'patch.linewidth': 0.0,
        'errorbar.capsize': 1.5,
        'legend.frameon': False, 'legend.handlelength': 1.4, 'legend.handletextpad': 0.4,
        'legend.borderaxespad': 0.2, 'legend.borderpad': 0.2, 'legend.labelspacing': 0.25,
        'legend.columnspacing': 0.9, 'grid.color': '#e3e3e3', 'grid.linewidth': 0.5,
        'savefig.dpi': 300, 'savefig.transparent': True,
    })
    _MPL_READY = True


_UPRIGHT = re.compile(r'(?<![\\A-Za-z])(\d+(?:\.\d+)?)|(?<!\\)([(),])')
_GREEK_UP = re.compile(r'\\(?:Gamma|Delta|Theta|Lambda|Xi|Pi|Sigma|Upsilon|Phi|Psi|Omega)(?![A-Za-z])')


def mt(s):
    r"""Upright digits, parentheses, commas and capital Greek letters inside the $...$ parts of a
    matplotlib label (TeX convention; with the Arial math fonts every character of a formula would
    otherwise be italic):
    mt(r'$10^6$ shots') -> r'$\mathrm{10}^\mathrm{6}$ shots'."""
    parts = s.split('$')
    for k in range(1, len(parts), 2):
        parts[k] = _UPRIGHT.sub(lambda m: r'\mathrm{' + (m.group(1) or m.group(2)) + '}', parts[k])
        parts[k] = _GREEK_UP.sub(lambda m: r'\mathrm{' + m.group(0) + '}', parts[k])   # capital Greek upright
    return '$'.join(parts)


def pow10(n):
    return mt(rf'$10^{{{n}}}$') if n < 0 else mt(rf'$10^{n}$')


def log_ticks(axis, lo, hi):
    """Major ticks 10^lo ... 10^hi labeled with upright digits; unlabeled minor ticks."""
    import numpy as np
    from matplotlib.ticker import FixedFormatter, FixedLocator, LogLocator, NullFormatter
    axis.set_major_locator(FixedLocator([10.0 ** n for n in range(lo, hi + 1)]))
    axis.set_major_formatter(FixedFormatter([pow10(n) for n in range(lo, hi + 1)]))
    axis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10), numticks=20))
    axis.set_minor_formatter(NullFormatter())


def new_plot(w, h, left, bottom, right=6.0, top=TOP):
    """matplotlib figure of w x h pt with one axes; the margins (pt) leave room for the labels."""
    setup_mpl()
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(w / 72.0, h / 72.0))
    ax = fig.add_axes([left / w, bottom / h, (w - left - right) / w, (h - bottom - top) / h])
    return fig, ax


def _check_text_sizes(mfig, stem, min_fs=FS):
    """Every text artist of a plot must be at least min_fs (default FS; math sub/superscripts are 0.7 FS)."""
    from matplotlib.text import Text
    bad = [(t.get_text(), t.get_fontsize()) for t in mfig.findobj(Text)
           if t.get_visible() and t.get_text().strip() and t.get_fontsize() < min_fs - 1e-6]
    if bad:
        raise ValueError(f'{stem}: text smaller than {min_fs} pt: {bad[:6]}')


def _check_plot_fonts(pdf):
    """The plot PDF may embed only the Arial family (a mathtext symbol missing from Arial would
    pull in Computer Modern or STIX)."""
    try:
        from pypdf import PdfReader
        page = PdfReader(str(pdf)).pages[0]
        fonts = {str(f.get_object().get('/BaseFont', '')).lstrip('/').split('+')[-1]
                 for f in (page['/Resources'].get('/Font') or {}).values()}
    except ImportError:
        raw = Path(pdf).read_bytes().decode('latin1', errors='ignore')
        fonts = {m.lstrip('/').split('+')[-1] for m in re.findall(r'/BaseFont\s*/([^\s/<>\[\]()]+)', raw)}
    bad = sorted(f for f in fonts if f and not f.startswith('Arial'))
    if bad:
        raise ValueError(f'{Path(pdf).name}: fonts other than Arial {bad}; avoid mathtext symbols that '
                         'Arial lacks (see setup_mpl)')


def _clean_svg(path):
    """Drop the metadata (date) so that rebuilding gives identical files."""
    try:
        from lxml import etree as _et
    except ImportError:
        import xml.etree.ElementTree as _et
    tree = _et.parse(str(path))
    root = tree.getroot()
    for md in list(root.findall('{http://www.w3.org/2000/svg}metadata')):
        root.remove(md)
    tree.write(str(path), xml_declaration=True, encoding='utf-8')


def save_plot(mfig, stem, outdir, min_fs=FS):
    """Save a matplotlib figure for the slide into outdir: PDF (vector, real Arial text; stamped into
    the final PDF), SVG with the text as outlines (what PowerPoint shows) and a PNG fallback.
    Returns a dict with the files and the size in pt."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    _check_text_sizes(mfig, stem, min_fs=min_fs)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    pdf, svg, png = outdir / f'{stem}.pdf', outdir / f'{stem}.svg', outdir / f'{stem}.png'
    mfig.savefig(pdf, metadata={'CreationDate': None, 'Producer': None})
    _check_plot_fonts(pdf)
    with mpl.rc_context({'svg.fonttype': 'path'}):
        mfig.savefig(svg)
    mfig.savefig(png, dpi=300)
    w, h = mfig.get_size_inches() * 72.0
    plt.close(mfig)
    _clean_svg(svg)
    return {'stem': stem, 'pdf': pdf, 'svg': svg, 'png': png, 'w': float(w), 'h': float(h)}


def save_pdf_no_vmargin(mfig, pdf, dpi=600):
    """Save a matplotlib figure as PDF cropped at the top and bottom to the drawn ink (no margins; the
    text boxes of matplotlib, e.g. of mathtext, extend beyond the glyphs, so the crop is taken from a
    rendering at `dpi`); the width is kept, so the PDF stays exactly as wide as the figure (\\textwidth
    or \\columnwidth)."""
    import io
    import numpy as np
    from matplotlib.transforms import Bbox
    w, h = mfig.get_size_inches()
    from matplotlib.image import imread
    buf = io.BytesIO()
    mfig.savefig(buf, format='png', dpi=dpi, transparent=True)
    buf.seek(0)
    ink = imread(buf)[..., 3]                                       # alpha: 0 where nothing is drawn
    rows = np.flatnonzero(ink.max(axis=1) > 0)
    px = ink.shape[0] / h                                           # pixels per inch of the rendering
    top, bottom = h - rows[0] / px, h - (rows[-1] + 1) / px         # inches from the bottom edge
    mfig.savefig(pdf, bbox_inches=Bbox([[0.0, bottom], [w, top]]), pad_inches=0,
                 metadata={'CreationDate': None, 'Producer': None})


def place_plot(fig, plot, x, y, name=None):
    """Insert a saved plot with its top-left corner at (x, y) at its natural size (scale 1).
    PowerPoint shows the SVG; the exported PDF gets matplotlib's own PDF at the same place."""
    name = name or f"plot {plot['stem']}"
    pic = fig.picture(plot['png'], x, y, plot['w'], plot['h'], svg=plot['svg'], name=name)
    fig.overlays.append({'name': name, 'pdf': str(plot['pdf']), 'x': x, 'y': y, 'w': plot['w'], 'h': plot['h']})
    return pic


# export
def export(pptx, pdf=None, overlays=()):
    """PDF exactly \\textwidth wide via LibreOffice (pptx2pdf.py), with the vector plots stamped in."""
    import json
    pptx = Path(pptx)
    pdf = Path(pdf) if pdf else pptx.with_suffix('.pdf')
    py = os.environ.get('UNO_PYTHON', sys.executable)       # a Python that can `import uno`
    cmd = [py, str(HERE / 'pptx2pdf.py'), str(pptx), str(pdf), f'{TEXTWIDTH:.6f}']
    with tempfile.TemporaryDirectory() as td:
        if overlays:
            man = Path(td) / 'overlays.json'
            man.write_text(json.dumps(list(overlays), indent=1))
            cmd += ['--overlay', str(man)]
        for _ in range(3):                                    # LibreOffice occasionally fails to start
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0:
                break
        if r.returncode:
            raise RuntimeError(f'pptx2pdf failed:\n{r.stdout}\n{r.stderr}')
        print(r.stdout.strip())
    return pdf


def finish(fig, name, outdir=None):
    """Save <name>.pptx and export <name>.pdf into outdir (default figures/)."""
    outdir = Path(outdir or FIGDIR)
    outdir.mkdir(parents=True, exist_ok=True)
    pptx = outdir / f'{name}.pptx'
    fig.save(pptx)
    pdf = export(pptx, outdir / f'{name}.pdf', overlays=fig.overlays)
    print('wrote', pptx, 'and', pdf)
    return pptx, pdf
