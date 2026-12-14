#!/usr/bin/env python3
"""Fig. 3 of the manuscript (fig:transversal): randomized benchmarking of the transversal gates, drawn
as an editable PowerPoint slide.

    python3 make_fig3_transversal_rb.py [outdir]        # default outdir: figures/

writes  Fig3.pptx            panel a is native PowerPoint shapes, panels b and c are
                                   matplotlib plots inserted at scale 1 (see common.py);
        Fig3.pdf                   the slide exported by LibreOffice (pptx2pdf.py).

Layout: panel a across the top, panels b and c below.
  a  experimental sequences drawn with native PowerPoint shapes:
     IRB (|0000>_L, QEC, m steps [g_k, QEC], recovery (g_m ... g_1)^-1, Z-basis readout), M-reference
     (HSH, N QEC cycles, (HSH)^-1) and the Z- and X-references
  b  block fidelity 1 - P_L versus the number of steps m = 1..5 (QEC cycles = m + 1) for the Z- and X-
     references, the M-reference and IRB (mean over the 20 sequences), with the fits 1 - P_L = B (1 - eps_L)^(4t)
     of Exp_transversal/analyze_logical.py; the references are placed at the same number of QEC cycles
  c  f_S / fbar_S of the 15 logical parities Zbar_S (transversal gate fidelity per parity) with the
     average F_t (= F_gate of Exp_transversal/analyze_rb.py, line) and its bootstrap error (band)

`figures/Fig3.pptx` is the master slide (pass `--rebuild-slide` only to recreate it from scratch):
  - Default / `--panels [outdir]`: generate standalone vector data panels `Fig3b.pdf` and `Fig3c.pdf`
    in `outdir` (default `figures/`).
  - `--update Fig3.pptx [Fig3.pdf]`: update panels b and c inside `Fig3.pptx` and stamp vector
    `Fig3b.pdf` and `Fig3c.pdf` into `Fig3.pdf`.

Data
  Exp_transversal/decoding_results/logical_exp.json      (analyze_logical.py)  panel b
  Exp_transversal/decoding_results/rb_analysis_exp.json  (analyze_rb.py)       panel c
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
from common import (
    C, CAP, ELW, GAP, I, INK, KET, LINE, LW_REF, MS, REPO, STEP, SUB, SUP, T, TOP, W, X_EDGE, Y_EDGE, Z_EDGE,
    finish, flow, mt, new_plot, panel, place_plot, runs_width, save_plot, setup_mpl)
from figlib import FS, Fig

import numpy as np

RESULTS = REPO / 'Exp_transversal' / 'decoding_results'
LOGICAL = RESULTS / 'logical_exp.json'
RB = RESULTS / 'rb_analysis_exp.json'

# geometry (pt)
HA = 118.0                           # height of a
HB = 168.0                           # height of b and c
WB = 205.0                           # width of b; c takes the rest
WC = W - WB - GAP
H = HA + GAP + HB
DOTS = '···'          # three middle dots (Arial has no U+22EF)


# panel a
def bracket(fig, xl, xr, y, up, label, name):
    """Square bracket over (up=True) or under the boxes from xl to xr, with its label."""
    d = 2.5 if up else -2.5
    fig.begin_group(name)
    fig.polyline([(xl, y + d), (xl, y), (xr, y), (xr, y + d)], color=INK, lw=0.6, name='bracket')
    w_ = runs_width(label) + 8
    fig.text((xl + xr) / 2 - w_ / 2, y - 12.5 if up else y + 1.5, w_, LINE, label, align='c', name='label')
    fig.end_group()


def panel_a(fig, X0, Y0):
    fig.begin_group('panel a')
    panel(fig, X0, Y0, W, HA, 'a')
    pad, gap = 6.0, 7.0
    prep = lambda kets: dict(runs=[T('Prepare ')] + kets, name='preparation', **STEP['state'])
    qec = lambda: dict(runs=[T('QEC')], name='QEC', **STEP['qec'])
    gate = lambda runs, name: dict(runs=runs, name=name, **STEP['gate'])
    dots = lambda: dict(runs=[T(DOTS)], name='dots', fill=None, line=None)
    rows = {
        'RB': [prep(KET('0000', 'L')), qec(),
               gate([I('g'), SUB('1')], 'g_1'), qec(), gate([I('g'), SUB('2')], 'g_2'), qec(), dots(),
               gate([I('g'), SUB('m', i=True)], 'g_m'), qec(),
               gate([T('('), I('g'), SUB('m', i=True), T(DOTS), I('g'), SUB('1'), T(')'), SUP('−1')], 'recovery'),
               dict(runs=[I('Z'), T('-basis readout')], name='Z readout', **STEP['readZ'])],
        'Z/X-reference': [prep(KET('0000', 'L') + [T(' or ')] + KET('++++', 'L')), qec(), qec(), dots(), qec(),
                          dict(runs=[I('Z'), T('- or '), I('X'), T('-basis readout')], name='Z or X readout', **STEP['read'])],
        'M-reference': [prep(KET('0000', 'L')), qec(), gate([I('HSH')], 'HSH'), qec(), qec(), dots(), qec(),
                        gate([T('('), I('HSH'), T(')'), SUP('−1')], '(HSH)^-1'),
                        dict(runs=[I('Z'), T('-basis readout')], name='Z readout', **STEP['readZ'])],
    }
    for items in rows.values():
        for it in items:
            it['w'] = round(runs_width(it['runs']) + (0.0 if it['name'] == 'dots' else pad), 1)
    xlab = X0 + 11.5                                  # row names
    x0 = X0 + 77.0                                    # left end of the rows
    ys = {'RB': Y0 + 37.0, 'Z/X-reference': Y0 + 67.0, 'M-reference': Y0 + 103.0}
    row_labels = {'RB': [T('IRB')], 'Z/X-reference': [I('Z'), T('/'), I('X'), T('-reference')], 'M-reference': [T('M-reference')]}
    for name, items in rows.items():
        fig.begin_group(f'row {name}')
        fig.text(xlab, ys[name] - LINE / 2, x0 - xlab - 4, LINE, row_labels[name], align='l', name='row name')
        xs = flow(fig, x0, ys[name], items, gap=gap, name='protocol')
        if name == 'RB':                              # step 1 = [g_1, QEC]
            bracket(fig, xs[2][0] - 1.5, xs[3][1] + 1.5, ys[name] - 8.5 - 3.5, True, [T('step 1')], 'step 1')
        if name == 'M-reference':                     # the N cycles between HSH and its inverse
            bracket(fig, xs[3][0] - 1.5, xs[6][1] + 1.5, ys[name] + 8.5 + 3.5, False, [I('N'), T(' cycles')],
                    'N cycles')
        assert xs[-1][1] <= X0 + W - 4.0, f'row {name} wider than the panel ({xs[-1][1]:.1f} pt)'
        fig.end_group()
    fig.end_group()


# panel b
SERIES_STYLE = {('memory', 'Z'): (C['Z'], 's', '$Z$-reference'), ('memory', 'X'): (C['X'], 's', '$X$-reference'),
                ('m_memory', 'Z'): (Y_EDGE, '^', 'M-reference'), ('rb', 'Z'): (INK, 'o', 'IRB')}


def plot_b(tmp):
    """Block fidelity 1 - P_L versus the number of Cliffords m (QEC cycles = m + 1)."""
    from matplotlib.lines import Line2D
    d = json.loads(LOGICAL.read_text())
    mfig, ax = new_plot(WB, HB, left=40.0, bottom=30.0, right=8.0, top=TOP)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(True)
    handles, labels = [], []
    for s in d['series']:
        col, mk, name = SERIES_STYLE[s['kind'], s['basis']]
        off = 0 if s['kind'] == 'memory' else 1       # fit variable t = N (memory: cycles), N or m otherwise
        x = np.array([r['rounds'] - 1 for r in s['points']], float)          # number of Cliffords
        y = 1 - np.array([r['P_L'] for r in s['points']])
        e = np.array([r['P_L_err'] for r in s['points']])
        ax.errorbar(x, y, e, fmt=mk, color=col, ms=MS, mec='none', elinewidth=ELW, capsize=CAP, capthick=ELW,
                    zorder=3)
        f = s['fit']
        if f:
            xx = np.linspace(x.min(), x.max(), 60)
            ax.plot(xx, f['B'] * f['A'] ** (xx + 1 - off), color=col, lw=LW_REF, zorder=2)
        handles.append(Line2D([], [], color=col, lw=LW_REF, marker=mk, ms=MS, mec='none'))
        labels.append(mt(f'{name}: {100 * f["eps_L"]:.2f}%') if f else mt(name))   # value without the symbol eps_L
    ax.set_xlim(0.6, 5.4)
    ax.set_xticks(range(1, 6))
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel(mt('IRB step, $m$'))
    ax.set_ylabel(mt('Block fidelity, $1-P_L$'))
    ax.legend(handles, labels, loc='upper right', borderaxespad=0.4, handlelength=1.4)
    return save_plot(mfig, 'fig3_b', tmp)


# panel c
C_LEFT, C_BOTTOM, C_RIGHT = 46.0, 50.0, 8.0
F_COLOR, F_BAND = '#c0392b', '#f2d7d5'               # F_gate line and band (as analyze_rb.py)


def plot_c(tmp):
    """f_S / fbar_S of the 15 parities Zbar_S, the transversal gate fidelity F_t (= F_gate of analyze_rb.py)
    and its bootstrap error."""
    from matplotlib import _mathtext_data
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    # \bar with Arial's modifier letter macron U+02C9 (Arial has no combining U+0304, which mathtext uses)
    _mathtext_data.tex2uni['combiningoverline'] = 0x02C9
    d = json.loads(RB.read_text())
    rows = d['parities']
    mfig, ax = new_plot(WC, HB, left=C_LEFT, bottom=C_BOTTOM, right=C_RIGHT, top=TOP)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(True)
    xs = np.arange(len(rows))
    F, Ferr = d['F_gate'], d['F_gate_err']
    ax.axhspan(F - Ferr, F + Ferr, color=F_BAND, lw=0, zorder=0)
    ax.axhline(F, color=F_COLOR, lw=LW_REF, zorder=1)
    ax.errorbar(xs, [r['g'] for r in rows], [r['g_err'] for r in rows], fmt='o', ms=MS, color=INK, mec='none',
                elinewidth=ELW, capsize=CAP, capthick=ELW, zorder=3)
    names = []
    for r in rows:
        S = [int(ch) for ch in r['S'] if ch.isdigit()]
        names.append(mt('$' + ''.join(rf'\bar{{Z}}_{q}' for q in S) + '$'))
    ax.set_xlim(-0.7, len(rows) - 0.3)
    ax.set_xticks(xs)
    ax.set_xticklabels(names, rotation=90, ha='center', va='top')
    ax.set_ylim(0.8, 1.0)
    ax.set_yticks([0.8, 0.85, 0.9, 0.95, 1.0])
    ax.set_yticklabels(['0.80', '0.85', '0.90', '0.95', '1.00'])
    ax.set_ylabel('Transversal\ngate fidelity')
    ax.legend([(Patch(color=F_BAND, lw=0), Line2D([], [], color=F_COLOR, lw=LW_REF))],
              [mt(rf'$F_{{\rm t}}$ = {100 * F:.1f}%')], loc='lower right', borderaxespad=0.5, handlelength=1.6)
    return save_plot(mfig, 'fig3_c', tmp)


# main
def build(outdir=None):
    import tempfile
    with tempfile.TemporaryDirectory(prefix='fig3_') as tmp:
        fig = Fig(W, H)
        panel_a(fig, 0.0, 0.0)
        y = HA + GAP
        pb, pc = plot_b(tmp), plot_c(tmp)
        for letter, x, plot in (('b', 0.0, pb), ('c', WB + GAP, pc)):
            fig.begin_group(f'panel {letter}')
            panel(fig, x, y, plot['w'], HB, letter)
            place_plot(fig, plot, x, y)
            fig.end_group()
        return finish(fig, 'Fig3', outdir)


def _pptx_pic_boxes(pptx):
    """Read slide size (sw, sh) in pt and the two picture boxes [(x, y, w, h), ...] sorted left-to-right
    directly from the .pptx ZIP archive (no python-pptx dependency needed)."""
    import xml.etree.ElementTree as ET
    import zipfile
    ns = {'p': 'http://schemas.openxmlformats.org/presentationml/2006/main',
          'a': 'http://schemas.openxmlformats.org/drawingml/2006/main'}
    with zipfile.ZipFile(pptx) as z:
        pres = ET.fromstring(z.read('ppt/presentation.xml'))
        sz = pres.find('p:sldSz', ns)
        sw, sh = int(sz.attrib['cx']) / 12700.0, int(sz.attrib['cy']) / 12700.0
        sld = ET.fromstring(z.read('ppt/slides/slide1.xml'))
        pics = []
        for pic in sld.findall('.//p:pic', ns):
            nv = pic.find('p:nvPicPr/p:cNvPr', ns)
            xf = pic.find('p:spPr/a:xfrm', ns)
            off, ext = xf.find('a:off', ns), xf.find('a:ext', ns)
            pics.append((int(off.attrib['x']) / 12700.0, int(off.attrib['y']) / 12700.0,
                         int(ext.attrib['cx']) / 12700.0, int(ext.attrib['cy']) / 12700.0,
                         nv.attrib.get('name', 'picture')))
    pics.sort(key=lambda t: t[0])
    assert len(pics) == 2, f'expected the two pictures b, c in {pptx}, found {len(pics)}'
    return sw, sh, pics


def _update_pptx_media_zip(pptx, plots):
    """Update the embedded PNG and SVG files of the two pictures inside `pptx` in place via zipfile
    when `python-pptx` is not installed (preserving the exact slide XML if media filenames exist)."""
    import posixpath
    import xml.etree.ElementTree as ET
    import zipfile
    ns = {'p': 'http://schemas.openxmlformats.org/presentationml/2006/main',
          'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
          'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
          'asvg': 'http://schemas.microsoft.com/office/drawing/2016/SVG/main'}
    r_embed = f"{{{ns['r']}}}embed"
    with zipfile.ZipFile(pptx, 'r') as zin:
        rels_xml = ET.fromstring(zin.read('ppt/slides/_rels/slide1.xml.rels'))
        rel_map = {el.attrib['Id']: posixpath.normpath(posixpath.join('ppt/slides', el.attrib['Target']))
                   for el in rels_xml}
        sld = ET.fromstring(zin.read('ppt/slides/slide1.xml'))
        pic_els = sorted(sld.findall('.//p:pic', ns),
                         key=lambda el: int(el.find('p:spPr/a:xfrm/a:off', ns).attrib['x']))
        replacements = {}
        for pic_el, plot in zip(pic_els, plots):
            blip = pic_el.find('.//a:blip', ns)
            if blip is not None and r_embed in blip.attrib and blip.attrib[r_embed] in rel_map:
                replacements[rel_map[blip.attrib[r_embed]]] = Path(plot['png']).read_bytes()
            svg_blip = pic_el.find('.//asvg:svgBlip', ns)
            if svg_blip is not None and r_embed in svg_blip.attrib and svg_blip.attrib[r_embed] in rel_map:
                replacements[rel_map[svg_blip.attrib[r_embed]]] = Path(plot['svg']).read_bytes()
        if not replacements or all(zin.read(k) == v for k, v in replacements.items()):
            return False
        entries = [(info, replacements.get(info.filename, zin.read(info.filename))) for info in zin.infolist()]
    tmp_pptx = Path(str(pptx) + '.tmp')
    with zipfile.ZipFile(tmp_pptx, 'w') as zout:
        for info, data in entries:
            zout.writestr(info, data)
    tmp_pptx.replace(pptx)
    return True


_PLOT_STREAM_MARKER = b'\n% === BEGIN_MAKE_FIG3_PLOTS ===\n'


def update(pptx, pdf=None):
    """Update panels b and c in `pptx` and stamp vector `Fig3b.pdf` and `Fig3c.pdf` into `pdf`."""
    import re
    import tempfile
    from pypdf import PdfReader, PdfWriter, Transformation
    from pypdf.generic import DecodedStreamObject, NameObject

    pptx = Path(pptx)
    pdf = Path(pdf) if pdf else pptx.with_suffix('.pdf')
    sw, sh, pic_boxes = _pptx_pic_boxes(pptx)
    try:
        import fontTools
        has_ft = True
    except ImportError:
        has_ft = False

    with tempfile.TemporaryDirectory(prefix='fig3_') as tmp:
        pre_b, pre_c = pdf.parent / 'Fig3b.pdf', pdf.parent / 'Fig3c.pdf'
        if not has_ft and pre_b.is_file() and pre_c.is_file():
            # Keep font-subsetted panel PDFs when running pypdf in an environment without fontTools
            rb, rc = PdfReader(str(pre_b)).pages[0].mediabox, PdfReader(str(pre_c)).pages[0].mediabox
            plots = ({'pdf': pre_b, 'w': float(rb.width), 'h': float(rb.height), 'png': None, 'svg': None},
                     {'pdf': pre_c, 'w': float(rc.width), 'h': float(rc.height), 'png': None, 'svg': None})
        else:
            plots = (plot_b(tmp), plot_c(tmp))

        stamps = []
        for (x, y, w, h, nm), plot in zip(pic_boxes, plots):
            assert abs(w - plot['w']) < 0.2 and abs(h - plot['h']) < 0.2, f'{nm}: size {w} x {h} changed'
            stamps.append(dict(pdf=plot['pdf'], x=x, y=y, w=w, h=h, pw=plot['w'], ph=plot['h']))

        if plots[0]['png'] is not None:
            try:
                from lxml import etree
                from pptx import Presentation
                from pptx.opc.constants import RELATIONSHIP_TYPE as RT
                from pptx.opc.package import Part
                from pptx.opc.packuri import PackURI
                from pptx.oxml.ns import qn
                prs = Presentation(str(pptx))
                slide = prs.slides[0]
                pics = sorted((s for s in slide.shapes if s.shape_type == 13), key=lambda s: s.left)
                asvg = 'http://schemas.microsoft.com/office/drawing/2016/SVG/main'
                for pic, plot in zip(pics, plots):
                    blip = pic._element.find('.//' + qn('a:blip'))
                    _, rid = slide.part.get_or_add_image_part(str(plot['png']))
                    blip.set(qn('r:embed'), rid)
                    for ext in blip.findall(qn('a:extLst')):
                        blip.remove(ext)
                    n = len([p for p in prs.part.package.iter_parts() if str(p.partname).endswith('.svg')]) + 1
                    svg_part = Part(PackURI(f'/ppt/media/plot_update{n}.svg'), 'image/svg+xml', prs.part.package,
                                    Path(plot['svg']).read_bytes())
                    svg_rid = slide.part.relate_to(svg_part, RT.IMAGE)
                    ext_lst = etree.SubElement(blip, qn('a:extLst'))
                    ext = etree.SubElement(ext_lst, qn('a:ext'))
                    ext.set('uri', '{96DAC541-7B7A-43D3-8B79-37D633B846F1}')
                    sb = etree.SubElement(ext, '{%s}svgBlip' % asvg, nsmap={'asvg': asvg})
                    sb.set(qn('r:embed'), svg_rid)
                used = set(re.findall(r'r:(?:embed|link|id)="([^"]+)"', slide._element.xml))
                for rId, rel in list(slide.part.rels.items()):
                    if rel.reltype == RT.IMAGE and rId not in used:
                        slide.part.drop_rel(rId)
                prs.save(str(pptx))
            except ImportError:
                _update_pptx_media_zip(pptx, plots)

        reader = PdfReader(str(pdf))
        wr = PdfWriter()
        page = wr.add_page(reader.pages[0])
        full_data = page.get_contents().get_data()
        base_data = full_data.split(_PLOT_STREAM_MARKER, 1)[0]
        # Strip PowerPoint's raster PNG fallbacks (/Im1, /Im2) so only pure vector plots appear
        cleaned_data = re.sub(rb'(?:/Perceptual\s+ri\s*)?q\s+[\d.\-\s]+cm\s+/Im\d+\s+Do\s+Q\s*', b'', base_data)
        new_base = DecodedStreamObject()
        new_base.set_data(cleaned_data + _PLOT_STREAM_MARKER)
        page[NameObject('/Contents')] = wr._add_object(new_base)

        res = page['/Resources'].get_object()
        if '/XObject' in res:
            xo = res['/XObject'].get_object()
            used_xo = {m.decode('latin1') for m in re.findall(rb'(/[A-Za-z0-9_]+)\s+Do\b', cleaned_data)}
            for k in list(xo.keys()):
                if k not in used_xo:
                    del xo[k]
        if '/Font' in res:
            fo = res['/Font'].get_object()
            used_fonts = {m.decode('latin1') for m in re.findall(rb'(/[A-Za-z0-9_]+)\s+[\d.]+\s+Tf\b', cleaned_data)}
            for k in list(fo.keys()):
                if k not in used_fonts:
                    del fo[k]

        x0, y0, x1, y1 = [float(v) for v in page.mediabox]
        sx, sy = (x1 - x0) / sw, (y1 - y0) / sh
        for st in stamps:
            t = Transformation().scale(sx * st['w'] / st['pw'], sy * st['h'] / st['ph']).translate(
                x0 + st['x'] * sx, y1 - (st['y'] + st['h']) * sy)
            page.merge_transformed_page(PdfReader(str(st['pdf'])).pages[0], t)
        page.compress_content_streams()
        tmp_pdf = Path(str(pdf) + '.tmp')
        with open(tmp_pdf, 'wb') as f:
            wr.write(f)
        tmp_pdf.replace(pdf)
    print('updated', pptx, 'and', pdf)
    return pptx, pdf


def panels(outdir=None):
    """The data plots b and c alone, as Fig3b.pdf and Fig3c.pdf in outdir (default figures/): the same vector
    PDFs that are placed in the slide, at their size in the slide (scale 1)."""
    import shutil
    import tempfile
    from common import FIGDIR
    outdir = Path(outdir or FIGDIR)
    outdir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='fig3_') as tmp:
        for name, plot in (('Fig3b', plot_b(tmp)), ('Fig3c', plot_c(tmp))):
            shutil.copy(plot['pdf'], outdir / f'{name}.pdf')
            print(f"wrote {outdir / f'{name}.pdf'} ({plot['w']:.1f} x {plot['h']:.1f} pt)")


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == '--update':
        update(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)          # slide [, its PDF]
    elif len(sys.argv) > 1 and sys.argv[1] == '--panels':
        panels(sys.argv[2] if len(sys.argv) > 2 else None)
    elif len(sys.argv) > 1 and sys.argv[1] == '--rebuild-slide':
        build(Path(sys.argv[2]) if len(sys.argv) > 2 else None)
    else:
        from common import FIGDIR
        outdir = Path(sys.argv[1]) if len(sys.argv) > 1 else FIGDIR
        panels(outdir)
        pptx_p, pdf_p = outdir / 'Fig3.pptx', outdir / 'Fig3.pdf'
        if pptx_p.is_file() and pdf_p.is_file():
            try:
                import pypdf
                update(pptx_p, pdf_p)
            except ImportError:
                print(f'kept {pdf_p} (install pypdf to restamp vector panels into Fig3.pdf)')
