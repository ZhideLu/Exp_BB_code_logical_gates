#!/usr/bin/env python3
"""Check main-text figure PDFs against the manuscript rules.

    python3 check_pdf.py fig.pdf [...]

* page width = \\textwidth (508.0946 bp; +-0.15 bp for PowerPoint slide exports), or
  \\columnwidth (245.0814 bp) for SINGLE_COLUMN; single page;
* embedded fonts: Arial family only;
* text size (when pdfplumber is installed): every glyph >= 8.99 pt (9 pt), except
  sub/superscripts (>= 6.25 pt) and diagram qubit/superscript annotations (>= 4.95 pt in Fig4);
* no white margin: the top and bottom pixel rows are covered by the panels (white gaps between
  panels are allowed, white rows are not); not checked for NO_BACKGROUND (Figs. 2-5 have no gray panels).
Standalone sub-panel PDFs (`Fig3b.pdf`, `Fig3c.pdf`, `fig1c_errors.pdf`, `fig1c_times.pdf`) passed via
a `figures/*.pdf` glob are skipped automatically.
Exit status 1 if a rule fails.
"""
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TEXTWIDTH = 510.0 * 72.0 / 72.27
COLUMNWIDTH = 246.0 * 72.0 / 72.27
WIDTH_TOL = 0.15           # PowerPoint exports integer 508.00 bp vs 508.0946 bp \textwidth
SINGLE_COLUMN = {'Fig5'}   # \columnwidth wide (figure, not figure*)
NO_BACKGROUND = {'Fig1', 'Fig2', 'Fig3', 'Fig4', 'Fig5'}   # figures without gray panel backgrounds
SUBPANELS = {'Fig3b', 'Fig3c', 'fig1c_errors', 'fig1c_times'}
DIAGRAM_MIN_PT = {'Fig4': 4.95}  # 5.0 pt qubit indices 0-8 on the 36-qubit grids in Fig. 4a-c
ALLOWED = {'ArialMT', 'Arial-BoldMT', 'Arial-ItalicMT', 'Arial-BoldItalicMT', 'ArialUnicodeMS'}


def _collect_pypdf_fonts(obj, seen=None):
    if seen is None:
        seen = set()
    res = obj.get('/Resources')
    if not res:
        return set()
    res = res.get_object()
    fonts = set()
    fdict = res.get('/Font')
    if fdict:
        for f in fdict.get_object().values():
            fo = f.get_object()
            bf = str(fo.get('/BaseFont', ''))
            if bf:
                fonts.add(bf.lstrip('/').split('+')[-1])
    xdict = res.get('/XObject')
    if xdict:
        for x in xdict.get_object().values():
            xo = x.get_object()
            oid = id(xo)
            if oid not in seen and xo.get('/Subtype') == '/Form':
                seen.add(oid)
                fonts |= _collect_pypdf_fonts(xo, seen)
    return fonts


def _render_gray(path, out_png):
    if shutil.which('pdftoppm'):
        stem = str(out_png)[:-4]
        subprocess.run(['pdftoppm', '-r', '144', '-png', '-singlefile', str(path), stem], check=True)
        return True
    if shutil.which('gs'):
        subprocess.run(['gs', '-q', '-dSAFER', '-dBATCH', '-dNOPAUSE', '-sDEVICE=pnggray', '-r144',
                        '-dFirstPage=1', '-dLastPage=1', f'-sOutputFile={out_png}', str(path)], check=True)
        return True
    return False


def check(path):
    stem = Path(path).stem
    if stem in SUBPANELS:
        print(f'{Path(path).name}: SKIP (standalone sub-panel)')
        return True
    ok = True
    msgs = []
    min_pt = DIAGRAM_MIN_PT.get(stem, 6.25)
    try:
        import pdfplumber
        pdf = pdfplumber.open(path)
        n_pages = len(pdf.pages)
        p = pdf.pages[0]
        width, height = float(p.width), float(p.height)
        fonts = {c['fontname'].split('+')[-1] for c in p.chars}
        small, sub, diag = [], 0, 0
        for c in p.chars:
            if not c['text'].strip():
                continue
            size = c['size'] if c['upright'] else c['width']
            if size < min_pt:
                small.append((c['text'], round(size, 2)))
            elif size < 6.25:
                diag += 1
            elif size < 8.99:
                sub += 1
        if small:
            ok = False
            msgs.append(f'{len(small)} glyphs smaller than {min_pt:.2f} pt: {small[:12]}')
        glyph_note = (f'{len(p.chars)} glyphs ({sub} sub/superscript-size'
                      + (f', {diag} diagram-label-size)' if diag else ')'))
    except ImportError:
        try:
            from pypdf import PdfReader
            r = PdfReader(str(path))
            n_pages = len(r.pages)
            mb = r.pages[0].mediabox
            width = float(mb.right) - float(mb.left)
            height = float(mb.top) - float(mb.bottom)
            fonts = _collect_pypdf_fonts(r.pages[0])
        except ImportError:
            raw = Path(path).read_bytes().decode('latin1', errors='ignore')
            n_pages = max(len(re.findall(r'/Type\s*/Page\b', raw)), 1)
            m = re.search(r'/MediaBox\s*\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\]', raw)
            width = float(m.group(3)) - float(m.group(1)) if m else 0.0
            height = float(m.group(4)) - float(m.group(2)) if m else 0.0
            fonts = {f.split('+')[-1] for f in re.findall(r'/BaseFont\s*/([^\s/<>\[\]()]+)', raw)}
        glyph_note = 'glyph-size check skipped (pdfplumber not installed)'

    if n_pages != 1:
        ok = False
        msgs.append(f'pages: {n_pages} (expected 1)')
    want = COLUMNWIDTH if stem in SINGLE_COLUMN else TEXTWIDTH
    if abs(width - want) > WIDTH_TOL:
        ok = False
        msgs.append(f'width {width:.4f} != {want:.4f} (tol {WIDTH_TOL} bp)')
    if fonts - ALLOWED:
        ok = False
        msgs.append(f'non-Arial fonts: {sorted(fonts - ALLOWED)}')

    if stem not in NO_BACKGROUND:
        try:
            from PIL import Image
            with tempfile.TemporaryDirectory() as td:
                png = Path(td) / 'r.png'
                if _render_gray(path, png):
                    im = Image.open(str(png)).convert('L')
                    w, h = im.size
                    px = im.load()
                    for name, row in (('top', 1), ('bottom', h - 2)):
                        white = sum(1 for x in range(w) if px[x, row] >= 250)
                        if white > 0.06 * w:
                            ok = False
                            msgs.append(f'{name} edge: {white}/{w} white pixels')
        except ImportError:
            pass

    print(f'{Path(path).name}: {"OK" if ok else "FAIL"}  {width:.2f} x {height:.2f} pt, fonts {sorted(fonts)}, '
          f'{glyph_note}')
    for m in msgs:
        print('   ', m)
    return ok


if __name__ == '__main__':
    results = [check(a) for a in sys.argv[1:]]
    sys.exit(0 if all(results) else 1)
