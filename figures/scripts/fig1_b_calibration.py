#!/usr/bin/env python3
"""Fig. 1c: calibration plots for the superconducting processor.

    python3 fig1_b_calibration.py [IN.pptx OUT.pptx] [--plots DIR]
    python3 fig1_b_calibration.py IN.pptx OUT.pptx --pdf OUT.pdf --panel-a-pdf PANEL_A.pdf   # preview

The two plots are saved as vector PDFs, as inserted in panel c of the slide (Arial embedded):
figures/fig1c_errors.pdf and figures/fig1c_times.pdf (--plots DIR: another directory).

Both plots have a black frame on all four sides, as wide as the labels on their left allow (2.5 pt from the
edges of the card). Colours: 1Q green, idle blue, CZ orange, Meas. purple (bars 20 % lighter, the photon
ring-down light purple).
Top: cumulative distributions of the error probabilities (x axis "Error"), dashed lines at the means
(named, without values; the 0.5 tick is not labelled):
  1Q       single-qubit gates, 36 qubits (sheet sq_gate)
  idle     idling during a CZ layer, 36 qubits, each the mean over the layers in which it idles (idle)
  CZ       CZ gates in the seven parallel layers of the QEC cycle, 102 couplers (CZ)
  Meas.    35 measured qubits (X6 is not measured): the three-state average readout error
           1 - (MF0 + MF1 + MF2)/3 (readout_3state; mean 7.1 %). The decoder and the simulations
           (Extended Data Tab. 1) keep the qubit-subspace approximation using half of 1 - (MF0 + MF1)/2
           (Experiment_params/experiment setup.md: the other half is read as |2> and discarded), not plotted here
Bottom: durations in a QEC cycle as horizontal bars (time runs to the right, as in panel b): 1Q 30 ns x 4
layers, CZ 80 ns x 7 layers, and the measurement (Meas.) as two bars, the pulse and the photon ring-down,
each the mean over the 17 measured check qubits (X6 is not measured) with its standard deviation
(readout_time; pulse + ring-down = 800 ns for every check qubit); x axis "Time (ns)", the 400 ns tick not labelled.
Data: Experiment_params/gate_readout_error.xlsx; the means are those of `Experiment_params/experiment setup.md`.

In the slide, the two plots form the group "panel c plots" (`GROUP`); re-running with IN.pptx and OUT.pptx
replaces them in place.
"""
import argparse
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import numpy as np

from common import (CAP, DASH, ELW, FIGDIR, FS, INK, LW, LW_REF, REPO, export, log_ticks,
                    new_plot, save_plot)
from figlib import text_width

XLSX = REPO / 'Experiment_params/gate_readout_error.xlsx'
E = 12700.0
GUTTER = 2.8                 # between the cards of the top row
GROUP = 'panel c plots'
ORDER = ['1Q', 'idle', 'CZ', 'readout']
NAME = {'1Q': '1Q', 'idle': 'idle', 'CZ': 'CZ', 'readout': 'Meas.'}           # as written in the figure
# Palette for the four operation classes in Fig. 1c (bars are 20% lighter)
COL = {'1Q': '#539e3f', 'idle': '#3b77b1', 'CZ': '#ef8636', 'readout': '#8d69b8'}


def tint(c, f):
    """Colour c mixed with white (fraction f of white)."""
    r, g, b = (int(c[i:i + 2], 16) for i in (1, 3, 5))
    return '#' + ''.join(f'{round(v + f * (255 - v)):02x}' for v in (r, g, b))


BAR = {k: tint(v, 0.2) for k, v in COL.items()}
DECAY = tint(COL['readout'], 0.55)             # photon ring-down: light measurement colour
MEAS_FS = 7.2                # font size (pt) for 'pulse' and 'photon ring-down' labels inside the frame
T1Q, N1Q, TCZ, NCZ = 30.0, 4, 80.0, 7          # ns per layer, layers per QEC cycle
HTOP = 88.0                  # height of the error plot (pt); the time plot takes the rest of the card
EDGE = 2.5                   # card edge to the leftmost label and to the right side of the frames (pt)
YPAD = 2.5                   # tick labels to the axis (pt)
CLEAR = 1.5                  # panel c: minimum clearance between a gate box and a CZ dot (pt)


def margins():
    """Left and right margins (pt) shared by both plots: the frames as wide as the labels on their left allow
    (the names of the time plot, 'Meas.' the longest; the error plot needs less: ticks, '0', 'CDF')."""
    times = max(text_width(NAME[k]) for k in ('1Q', 'CZ', 'readout')) + YPAD
    errors = 3.0 + YPAD + text_width('0') + 3.0 + 0.93 * FS        # tick, pad, label, labelpad, 'CDF' (rotated)
    return max(times, errors) + EDGE, EDGE


# data
def load(path=XLSX):
    import openpyxl
    wb = openpyxl.load_workbook(path, data_only=True)

    def rows(sheet):
        it = wb[sheet].iter_rows(values_only=True)
        next(it)
        return [r for r in it if r[0] is not None]

    err = {'1Q': np.array([r[1] for r in rows('sq_gate')], float),
           'idle': np.array([np.mean([v for v in r[1:] if v is not None]) for r in rows('idle')
                             if any(v is not None for v in r[1:])], float),
           'CZ': np.array([v for r in rows('CZ') for v in r[1:] if v is not None], float),
           'readout': np.array([1 - (r[1] + r[2] + r[3]) / 3 for r in rows('readout_3state') if r[0] != 'q_X6'], float)}
    t = [r for r in rows('readout_time') if r[0] != 'q_X6']
    times = {'pulse': np.array([r[1] for r in t], float), 'decay': np.array([r[2] for r in t], float),
             'length': np.array([r[3] for r in t], float)}
    assert len(err['1Q']) == 36 and len(err['idle']) == 36 and len(err['CZ']) == 102 and len(err['readout']) == 35
    assert len(t) == 17 and np.allclose(times['pulse'] + times['decay'], times['length'])
    return err, times


# plots
def frame(ax):
    """Black frame on all four sides (the style of the other plots shows only the left and bottom axes)."""
    for side in ('left', 'right', 'top', 'bottom'):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(INK)
        ax.spines[side].set_linewidth(0.75)
    ax.tick_params(colors=INK, which='both')


def plot_errors(err, w, h, tmp):
    """Cumulative distributions (steps) and their means (dashed), names above the means in one row."""
    import matplotlib.transforms as mtrans
    left, right = margins()
    top = 11.0
    mfig, ax = new_plot(w, h, left=left, bottom=26.0, right=right, top=top)
    lo, hi = 3e-4, 4e-1                                  # three-state readout errors reach 0.217 (R8)
    for name in ORDER:
        s = np.sort(err[name])
        n = len(s)
        ax.step(np.r_[lo, s, hi], np.r_[0, np.arange(1, n + 1) / n, 1], where='post', color=COL[name], lw=LW,
                zorder=3)
        ax.axvline(s.mean(), color=COL[name], lw=LW_REF, ls=DASH, zorder=2)
    ax.set_xscale('log')
    ax.set_xlim(lo, hi)
    log_ticks(ax.xaxis, -3, -1)
    ax.set_ylim(-0.05, 1.05)                          # the plateaus at 0 and 1 stay off the frame
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(['0', '', '1'])                 # 0.5: tick only
    ax.tick_params(axis='y', pad=YPAD)
    ax.set_xlabel('Error', labelpad=2)
    frame(ax)
    ax.set_ylabel('CDF', labelpad=3)
    tr = mtrans.blended_transform_factory(ax.transData, mfig.transFigure)
    y = 1 - ((top - 3.5) / h)                          # single row above the top frame (3.5 pt clearance)
    dx = {'1Q': -4.5, 'idle': 0.0, 'CZ': 1.5, 'readout': 3.5}  # pt offsets so all four labels sit side-by-side
    for name in ORDER:
        ax.annotate(NAME[name], (err[name].mean(), y), xycoords=tr, xytext=(dx[name], 0),
                    textcoords='offset points', ha='center', va='baseline', color=COL[name])
    return save_plot(mfig, 'fig1c_errors', tmp)


def plot_times(times, w, h, tmp):
    """Horizontal bars (time runs to the right, as in the circuit of panel c): the 1Q and CZ layers of one QEC
    cycle (30 ns x 4, 80 ns x 7) and the measurement, its pulse and its photon ring-down as two bars with the
    standard deviation over the check qubits; each bar named or counted at its end."""
    from matplotlib.patches import Rectangle
    left, right = margins()
    mfig, ax = new_plot(w, h, left=left, bottom=26.0, right=right, top=5.0)
    rows = {'1Q': 0.0, 'CZ': 0.95, 'pulse': 2.0, 'decay': 2.85}
    bh, bh2 = 0.565, 0.56                               # bar thickness (units of the rows)
    ns_per_pt = 1000.0 / (w - left - right)
    x_in = 0.375 * ns_per_pt                            # inner edge of the 0.75 pt left frame spine
    gap_lw = 0.40                                       # interior white divider width (pt) for both 1Q and CZ
    for name, n, dt in (('1Q', N1Q, T1Q), ('CZ', NCZ, TCZ)):
        y = rows[name]
        ax.add_patch(Rectangle((0, y - bh / 2), n * dt, bh, facecolor=BAR[name], edgecolor='none', zorder=2))
        if n > 1:
            g = gap_lw * ns_per_pt
            bw = (n * dt - x_in - (n - 1) * g) / n      # equal visible width for all n segments
            xs = [x_in + k * bw + (k - 0.5) * g for k in range(1, n)]
            ax.vlines(xs, y - bh / 2 - 0.02, y + bh / 2 + 0.02, colors='white', lw=gap_lw,
                      capstyle='butt', zorder=3)
        ax.annotate(f'{dt:.0f}\u2009\u00d7\u2009{n}', (n * dt, y), xytext=(2.0, 0), textcoords='offset points',
                    ha='left', va='center_baseline', color=INK)
    out = {}
    for name, face, label in (('pulse', BAR['readout'], 'pulse'), ('decay', DECAY, 'photon ring-down')):
        v = times[name]
        m, sd = v.mean(), v.std(ddof=1)
        y = rows[name]
        ax.add_patch(Rectangle((0, y - bh2 / 2), m, bh2, facecolor=face, edgecolor='none'))
        ax.errorbar([m], [y], xerr=[sd], fmt='none', ecolor=INK, elinewidth=ELW, capsize=CAP, capthick=ELW, zorder=5)
        ax.annotate(label, (m + sd, y), xytext=(2.5, 0), textcoords='offset points', ha='left',
                    va='center_baseline', color=INK, fontsize=MEAS_FS)
        out[name] = (m, sd)
    ax.set_ylim(rows['decay'] + 0.6, rows['1Q'] - 0.5)   # top to bottom; room for descenders of 'photon ring-down'
    ax.set_yticks([rows['1Q'], rows['CZ'], (rows['pulse'] + rows['decay']) / 2])
    ax.set_yticklabels(['1Q', 'CZ', NAME['readout']])
    ax.tick_params(axis='y', length=0, pad=YPAD)
    ax.set_xlim(0, 1000)
    ax.set_xticks([0, 400, 800])
    ax.set_xticklabels(['0', '', '800'])                 # 400: tick only
    ax.set_xlabel('Time (ns)', labelpad=2)
    frame(ax)
    return (save_plot(mfig, 'fig1c_times', tmp, min_fs=MEAS_FS),
            (out['pulse'][0], out['decay'][0], out['pulse'][1], out['decay'][1]))


# slide geometry
def by_name(shapes, name):
    return [s for s in shapes if s.name == name]


def cards(slide):
    """The cards of panels b and c (top row, left to right after panel a)."""
    top = sorted((s for s in slide.shapes if s.name == 'card' and s.top / E < 20), key=lambda s: s.left)
    if len(top) != 2:
        raise SystemExit(f'expected the cards of panels b and c in the top row, found {len(top)}')
    return top


def xfrm(el):
    """a:xfrm of a shape or group element."""
    from pptx.oxml.ns import qn
    sp = el.find(qn('p:grpSpPr'))
    if sp is None:
        sp = el.find(qn('p:spPr'))
    return sp.find(qn('a:xfrm'))


def shift_x(el, dx):
    from pptx.oxml.ns import qn
    off = xfrm(el).find(qn('a:off'))
    off.set('x', str(int(round(int(off.get('x')) + dx * E))))


def box(el):
    """(x0, x1) of an element in the coordinates of its parent."""
    from pptx.oxml.ns import qn
    x = xfrm(el)
    x0 = int(x.find(qn('a:off')).get('x')) / E
    return x0, x0 + int(x.find(qn('a:ext')).get('cx')) / E


def refit(grp):
    """Group extents from its children (keeps the child-to-parent translation, scale 1)."""
    from pptx.oxml.ns import qn
    kids = [k for k in grp if k.tag in (qn('p:sp'), qn('p:grpSp'), qn('p:cxnSp'), qn('p:pic'))]
    for k in kids:
        if k.tag == qn('p:grpSp'):
            refit(k)
    xs, ys = [], []
    for k in kids:
        x = xfrm(k)
        ox, oy = int(x.find(qn('a:off')).get('x')), int(x.find(qn('a:off')).get('y'))
        cx, cy = int(x.find(qn('a:ext')).get('cx')), int(x.find(qn('a:ext')).get('cy'))
        xs += [ox, ox + cx]
        ys += [oy, oy + cy]
    g = xfrm(grp)
    off, ext, choff, chext = (g.find(qn(t)) for t in ('a:off', 'a:ext', 'a:chOff', 'a:chExt'))
    tx = int(off.get('x')) - int(choff.get('x'))
    ty = int(off.get('y')) - int(choff.get('y'))
    assert ext.get('cx') == chext.get('cx') and ext.get('cy') == chext.get('cy'), 'scaled group'
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    choff.set('x', str(x0)); choff.set('y', str(y0))
    chext.set('cx', str(x1 - x0)); chext.set('cy', str(y1 - y0))
    off.set('x', str(x0 + tx)); off.set('y', str(y0 + ty))
    ext.set('cx', str(x1 - x0)); ext.set('cy', str(y1 - y0))


def name_of(el):
    from pptx.oxml.ns import qn
    nv = el.find(qn('p:nvGrpSpPr')) if el.tag == qn('p:grpSp') else None
    if nv is None:
        nv = next(iter(el))
    return nv.find(qn('p:cNvPr')).get('name')


def kids(el, name=None):
    from pptx.oxml.ns import qn
    return [k for k in el if k.tag in (qn('p:sp'), qn('p:grpSp'), qn('p:cxnSp'), qn('p:pic'))
            and (name is None or name_of(k) == name)]


def narrow_panel_c(pc, dx):
    """Move the columns of the circuit of panel c closer together by dx in total (dx > 0): returns the
    clearances after the change. Columns: single-qubit layers (H boxes), CZ layers (numbers, stems,
    edge types), the readout; the lanes are shortened by dx at their right end."""
    from pptx.oxml.ns import qn
    layers, readout, lanes = kids(pc, 'layers')[0], kids(pc, 'readout')[0], kids(pc, 'lanes')[0]
    items = []                                           # (centre, kind, element, half-width of the stems)
    for k in kids(layers):
        x0, x1 = box(k)
        nm = name_of(k)
        if nm.startswith('H on'):
            items.append(((x0 + x1) / 2, 'H', k))
        else:                                            # 'layer n', 'layer n: X checks', 'edge type ..', 'idle ..'
            items.append(((x0 + x1) / 2, 'CZ', k))
    ro0, ro1 = box(readout)
    # columns: cluster the centres (the stems of layers 3-5 are offset by 2.6 pt from the layer centre)
    cols = []
    for c, kind, k in sorted(items, key=lambda t: t[0]):
        if cols and cols[-1]['kind'] == kind and abs(c - cols[-1]['ref']) < 8.0:     # columns >= 14 pt apart
            cols[-1]['els'].append((c, k))
        else:
            cols.append({'kind': kind, 'ref': c, 'els': [(c, k)]})
    for col in cols:
        if col['kind'] == 'CZ':                          # centre of a CZ layer: its number
            num = [c for c, k in col['els'] if name_of(k).startswith('layer') and ':' not in name_of(k)]
            col['ref'] = num[0]
            col['half'] = max(abs(c - col['ref']) for c, k in col['els'] if ':' in name_of(k)) + 1.9
        else:
            col['half'] = 5.25                           # half-width of the H boxes
    dd = [k for k in kids(readout) if name_of(k) == 'DD'][0]
    d0, d1 = box(dd)
    ro_ref, ro_half = (d0 + d1) / 2, (d1 - d0) / 2
    cols.append({'kind': 'RO', 'ref': ro_ref, 'half': ro_half, 'els': []})
    # gaps and their minima: an H box and a CZ dot (or the DD box) CLEAR apart; CZ layers 15 pt apart (labels)
    gaps = []
    for a, b in zip(cols, cols[1:]):
        g = b['ref'] - a['ref']
        gmin = 15.0 if a['kind'] == b['kind'] == 'CZ' else a['half'] + b['half'] + CLEAR
        gaps.append((g, gmin))
    slack = sum(g - m for g, m in gaps)
    if dx > slack + 1e-6:
        raise SystemExit(f'panel c can be narrowed by at most {slack:.1f} pt (asked {dx:.1f})')
    f = dx / slack
    new = [cols[0]['ref']]
    for (g, m) in gaps:
        new.append(new[-1] + g - f * (g - m))
    for col, x in zip(cols, new):
        for c, k in col['els']:
            shift_x(k, x - col['ref'])
    shift_x(readout, new[-1] - cols[-1]['ref'])
    for lane in kids(lanes):
        ext = xfrm(lane).find(qn('a:ext'))
        ext.set('cx', str(int(round(int(ext.get('cx')) - dx * E))))
    refit(layers); refit(readout); refit(lanes); refit(pc)
    return [(round(g - f * (g - m), 2), round(g - f * (g - m) - m + (CLEAR if m != 15.0 else 0), 2))
            for g, m in gaps]


def widen_b(slide, wb):
    """Panel b to width wb (None: as it is), panel c narrowed by as much (card, letter and circuit; heading
    centred)."""
    from pptx.oxml.ns import qn
    cb, cc = cards(slide)
    dx = 0.0 if wb is None else wb - cb.width / E
    if abs(dx) < 0.01:
        return 0.0, None
    if dx < 0:
        raise SystemExit('narrowing panel b is not supported')
    pc = by_name(slide.shapes, 'panel c')[0]
    clear = narrow_panel_c(pc._element, dx)
    cb.width = int(round(wb * E))
    cc.left = int(round(cc.left + dx * E))
    cc.width = int(round(cc.width - dx * E))
    shift_x(pc._element, dx)
    head = [k for k in kids(pc._element) if name_of(k) == 'heading'][0]
    h0, h1 = box(head)
    g = xfrm(pc._element)
    tx = (int(g.find(qn('a:off')).get('x')) - int(g.find(qn('a:chOff')).get('x'))) / E
    centre = (cc.left + cc.width / 2) / E - tx                    # card centre in the group's coordinates
    shift_x(head, centre - (h0 + h1) / 2)
    refit(pc._element)
    return dx, clear


# pictures
def remove_plots(slide):
    """Remove the group (or standalone pictures) of the calibration plots and drop unused rels."""
    from lxml import etree
    from pptx.oxml.ns import qn
    removed_els = []
    for nm in (GROUP, 'panel b plots'):
        for g in by_name(slide.shapes, nm):
            removed_els.append(g._element)
    for p in list(slide.shapes):
        if p.shape_type == 13 and p.left / E > 380 and p.top / E < 160:
            removed_els.append(p._element)
    rids = set()
    for el in removed_els:
        rids.update(e.get(qn('r:embed')) for e in el.iter() if e.get(qn('r:embed')))
        if el.getparent() is not None:
            el.getparent().remove(el)
    if rids:
        xml = etree.tostring(slide._element).decode()
        for rid in rids:
            if f'"{rid}"' not in xml:
                slide.part.drop_rel(rid)


def panel_c_geometry(slide):
    """Return (x, y_err, y_time, w, h_time, anchor_el) for the calibration plots on the slide."""
    top_cards = sorted((s for s in slide.shapes if s.name == 'card' and s.top / E < 20), key=lambda s: s.left)
    if len(top_cards) == 2:
        cb = top_cards[0]
        x, y, w, h = (v / E for v in (cb.left, cb.top, cb.width, cb.height))
        return x, y, y + HTOP, w, h - HTOP, cb._element
    for nm in (GROUP, 'panel b plots'):
        gs = by_name(slide.shapes, nm)
        if gs:
            g = gs[0]
            x, y, w, h = (v / E for v in (g.left, g.top, g.width, g.height))
            return x, y, y + HTOP + 1.09, w, max(h - HTOP - 1.09, 74.493622), None
    pics = sorted((s for s in slide.shapes if s.shape_type == 13 and s.left / E > 380 and s.top / E < 160),
                  key=lambda s: s.top)
    if len(pics) >= 2:
        p0, p1 = pics[0], pics[1]
        return p0.left / E, p0.top / E, p1.top / E, 120.254567, 74.493622, None
    return 386.36, 0.75, 89.84, 120.254567, 74.493622, None


def add_picture(slide, plot, x, y, name):
    """PNG picture with the SVG as its PowerPoint (2016+) image, at its natural size."""
    from lxml import etree
    from pptx.opc.constants import RELATIONSHIP_TYPE as RT
    from pptx.opc.package import Part
    from pptx.opc.packuri import PackURI
    from pptx.oxml.ns import qn
    pic = slide.shapes.add_picture(str(plot['png']), int(round(x * E)), int(round(y * E)),
                                   int(round(plot['w'] * E)), int(round(plot['h'] * E)))
    pic.name = name
    data = Path(plot['svg']).read_bytes()
    uri = PackURI(f'/ppt/media/{plot["stem"]}_{hashlib.sha1(data).hexdigest()[:8]}.svg')
    part = Part(uri, 'image/svg+xml', slide.part.package, data)
    rid = slide.part.relate_to(part, RT.IMAGE)
    blip = pic._element.find('.//' + qn('a:blip'))
    lst = blip.find(qn('a:extLst'))
    if lst is None:
        lst = etree.SubElement(blip, qn('a:extLst'))
    ext = etree.SubElement(lst, qn('a:ext'))
    ext.set('uri', '{96DAC541-7B7A-43D3-8B79-37D633B846F1}')
    asvg = 'http://schemas.microsoft.com/office/drawing/2016/SVG/main'
    etree.SubElement(ext, '{%s}svgBlip' % asvg, nsmap={'asvg': asvg}).set(qn('r:embed'), rid)
    return pic


def build(inp=None, out=None, wb=None, pdf=None, panel_a_pdf=None, plots=FIGDIR):
    import shutil
    import tempfile
    err, times = load()
    tmp = Path(tempfile.mkdtemp(prefix='fig1c_'))
    dx, clear = 0.0, None
    if inp is not None:
        from pptx import Presentation
        prs = Presentation(inp)
        slide = prs.slides[0]
        if wb is not None:
            dx, clear = widen_b(slide, wb)
        x, y, y_time, w, h_time, anchor = panel_c_geometry(slide)
        remove_plots(slide)
    else:
        x, y, y_time, w, h_time, anchor = 386.36, 0.75, 89.84, 120.254567, 74.493622, None
    p_err = plot_errors(err, w, HTOP, tmp)
    p_time, (pm, dm, sp, sdc) = plot_times(times, w, h_time, tmp)
    print(f'panel c: {w:.2f} x {HTOP + h_time:.2f} pt'
          + (f' (widened by {dx:.2f} pt; other panel narrowed, gaps/clearances {clear})' if dx else ''))
    print('means: ' + ', '.join(f'{k} {100 * v.mean():.3g}% (n = {len(v)})' for k, v in err.items()))
    print(f'measurement (17 measured check qubits): pulse {pm:.0f} +- {sp:.0f} ns, photon ring-down {dm:.0f} +- {sdc:.0f} ns')
    if inp is not None and out is not None:
        pics = [add_picture(slide, p_err, x, y, 'plot errors'), add_picture(slide, p_time, x, y_time, 'plot times')]
        grp = slide.shapes.add_group_shape(pics)
        grp.name = GROUP
        if anchor is not None:
            anchor.addnext(grp._element)
        prs.save(out)
        print('wrote', out)
    if plots:                                           # the plots alone, as vector PDFs
        Path(plots).mkdir(parents=True, exist_ok=True)
        for p in (p_err, p_time):
            shutil.copyfile(p['pdf'], Path(plots) / p['pdf'].name)
            print(f"wrote {Path(plots) / p['pdf'].name} ({p['w']:.2f} x {p['h']:.2f} pt)")
    if pdf and inp is not None and out is not None:
        overlays = []
        if panel_a_pdf:
            from pypdf import PdfReader, PdfWriter, Transformation
            from pypdf.generic import RectangleObject
            pic = [s for s in slide.shapes if s.shape_type == 13][0]
            px, py, pw_, ph_ = (v / E for v in (pic.left, pic.top, pic.width, pic.height))
            page = PdfReader(panel_a_pdf).pages[0]
            sw, sh = float(page.mediabox.width), float(page.mediabox.height)
            page.add_transformation(Transformation().translate(-float(page.mediabox.left), -float(page.mediabox.bottom))
                                    .scale(pw_ / sw, ph_ / sh))
            page.mediabox = page.cropbox = RectangleObject([0, 0, pw_, ph_])
            wr = PdfWriter(); wr.add_page(page)
            with open(tmp / 'panel_a.pdf', 'wb') as fh:
                wr.write(fh)
            overlays.append({'name': pic.name, 'pdf': str(tmp / 'panel_a.pdf'), 'x': px, 'y': py, 'w': pw_, 'h': ph_})
        for p, yy, nm in ((p_err, y, 'plot errors'), (p_time, y_time, 'plot times')):   # hidden, PDF stamped
            overlays.append({'name': nm, 'pdf': str(p['pdf']), 'x': x, 'y': yy, 'w': p['w'], 'h': p['h']})
        export(out, pdf, overlays=overlays)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('inp', nargs='?'); ap.add_argument('out', nargs='?')
    ap.add_argument('--wb', type=float, help='optional width override (pt) for the calibration card')
    ap.add_argument('--pdf', help='also export a LibreOffice preview PDF')
    ap.add_argument('--panel-a-pdf', help='PDF to stamp over the picture of panel a in the preview')
    ap.add_argument('--plots', default=str(FIGDIR),
                    help='directory for the plots as PDF, fig1c_errors.pdf and fig1c_times.pdf (default: figures/)')
    a = ap.parse_args()
    if (a.inp is None) != (a.out is None):
        ap.error('provide both IN.pptx and OUT.pptx, or neither (for standalone plot PDFs only)')
    build(a.inp, a.out, a.wb, a.pdf, a.panel_a_pdf, a.plots)


if __name__ == '__main__':
    main()
