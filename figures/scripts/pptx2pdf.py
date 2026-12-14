#!/usr/bin/env python3
"""Export a one-slide PPTX to PDF with LibreOffice, the way PowerPoint would draw it.

    python3 pptx2pdf.py in.pptx out.pdf [width_bp] [--overlay overlays.json]

* Sub/superscripts: PowerPoint draws them at 2/3 of the run size, offset by 25 % (sub) or
  30 % (sup) of that reduced size; LibreOffice's PPTX import uses 58 % instead.  The runs are
  adjusted through UNO before the export.
* --overlay: a JSON list of {name, pdf, x, y, w, h} (pt, slide coordinates).  The pictures with
  these names (the SVG/PNG versions of matplotlib plots) are hidden, and the given vector PDFs
  are stamped into the exported page at the same place, so the plots keep matplotlib's own
  vector output with real Arial text.
* The page is the slide.  If width_bp is given, the page is scaled uniformly to exactly that
  width (LibreOffice stores the slide size in 1/100 mm, i.e. to within 0.03 pt).

Needs a Python that can `import uno` (Linux: python3-uno; macOS: LibreOffice's own python),
python-pptx and pypdf.  The soffice executable can be set with the environment variable SOFFICE.
"""
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time

import uno
from com.sun.star.beans import PropertyValue


def PV(name, value):
    p = PropertyValue(); p.Name = name; p.Value = value
    return p


def _walk(shape):
    yield shape
    if shape.supportsService('com.sun.star.drawing.GroupShape'):
        for i in range(shape.Count):
            yield from _walk(shape.getByIndex(i))


def _fix_scripts(shape, log):
    if not shape.supportsService('com.sun.star.drawing.Text') or \
            shape.supportsService('com.sun.star.drawing.GroupShape'):
        return
    pe = shape.getText().createEnumeration()
    while pe.hasMoreElements():
        it = pe.nextElement().createEnumeration()
        while it.hasMoreElements():
            por = it.nextElement()
            esc = por.CharEscapement
            if esc != 0:
                log.append(por.getString())
                por.CharEscapementHeight = 67                 # 2/3 of the run size
                por.CharEscapement = -17 if esc < 0 else 20   # 25 % / 30 % of the reduced size


def _free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def export(inp, out, hide=()):
    soffice = os.environ.get('SOFFICE') or shutil.which('soffice') or shutil.which('libreoffice')
    port = _free_port()
    prof = tempfile.mkdtemp(prefix='lo_profile_')
    proc = subprocess.Popen([soffice, f'-env:UserInstallation=file://{prof}', '--headless', '--invisible',
                             '--norestore', '--nologo', '--nodefault',
                             f'--accept=socket,host=127.0.0.1,port={port};urp;'],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        local = uno.getComponentContext()
        resolver = local.ServiceManager.createInstanceWithContext('com.sun.star.bridge.UnoUrlResolver', local)
        ctx = None
        for _ in range(240):
            try:
                ctx = resolver.resolve(f'uno:socket,host=127.0.0.1,port={port};urp;StarOffice.ComponentContext')
                break
            except Exception:
                time.sleep(0.5)
        if ctx is None:
            raise RuntimeError('could not connect to LibreOffice')
        desktop = ctx.ServiceManager.createInstanceWithContext('com.sun.star.frame.Desktop', ctx)
        doc = None
        for _ in range(60):          # a freshly started instance may not load documents yet
            try:
                doc = desktop.loadComponentFromURL(uno.systemPathToFileUrl(os.path.abspath(inp)), '_blank', 0,
                                                   (PV('Hidden', True),))
            except Exception:
                doc = None
            if doc is not None:
                break
            time.sleep(1.0)
        if doc is None:
            raise RuntimeError(f'LibreOffice could not load {inp}')
        log, hidden = [], []
        hide = set(hide)
        for k in range(doc.DrawPages.Count):
            page = doc.DrawPages.getByIndex(k)
            for i in range(page.Count):
                for sh in _walk(page.getByIndex(i)):
                    _fix_scripts(sh, log)
                    if hide and sh.Name in hide:
                        sh.Visible = False
                        hidden.append(sh.Name)
        missing = hide - set(hidden)
        if missing:
            raise RuntimeError(f'overlay pictures not found in the slide: {sorted(missing)}')
        fd = uno.Any('[]com.sun.star.beans.PropertyValue', (
            PV('UseLosslessCompression', True), PV('ReduceImageResolution', False),
            PV('ExportNotesPages', False), PV('UseTaggedPDF', False), PV('EmbedStandardFonts', True)))
        doc.storeToURL(uno.systemPathToFileUrl(os.path.abspath(out)),
                       (PV('FilterName', 'impress_pdf_Export'), PV('FilterData', fd)))
        doc.close(True)
        try:
            desktop.terminate()
        except Exception:
            pass
        return log
    finally:
        time.sleep(0.5)
        proc.terminate()
        try:
            proc.wait(15)
        except Exception:
            proc.kill()
        shutil.rmtree(prof, ignore_errors=True)


def embedded_fonts(pdf):
    from pypdf import PdfReader
    page = PdfReader(pdf).pages[0]
    return sorted({str(f.get_object().get('/BaseFont', '')).split('+')[-1]
                   for f in (page['/Resources'].get('/Font') or {}).values()})


def stamp(pdf_in, pdf_out, overlays, slide_w, slide_h):
    """Stamp the vector plots into the page (slide coordinates in pt, origin top-left)."""
    from pypdf import PdfReader, PdfWriter, Transformation
    page = PdfReader(pdf_in).pages[0]
    x0, y0, x1, y1 = [float(v) for v in page.mediabox]
    sx, sy = (x1 - x0) / slide_w, (y1 - y0) / slide_h
    for ov in overlays:
        plot = PdfReader(ov['pdf']).pages[0]
        pw, ph = float(plot.mediabox.width), float(plot.mediabox.height)
        if abs(pw - ov['w']) > 0.05 or abs(ph - ov['h']) > 0.05:
            raise RuntimeError(f"{ov['pdf']}: size {pw:.2f} x {ph:.2f} differs from the picture")
        t = Transformation().scale(sx, sy).translate(x0 + ov['x'] * sx, y1 - (ov['y'] + ov['h']) * sy)
        page.merge_transformed_page(plot, t)
    w = PdfWriter()
    w.add_page(page)
    with open(pdf_out, 'wb') as f:
        w.write(f)


def fit_width(pdf_in, pdf_out, width_bp):
    from pypdf import PdfReader, PdfWriter, Transformation
    from pypdf.generic import RectangleObject
    page = PdfReader(pdf_in).pages[0]
    x0, y0, x1, y1 = [float(v) for v in page.mediabox]
    s = width_bp / (x1 - x0)
    page.add_transformation(Transformation().translate(-x0, -y0).scale(s, s))
    box = RectangleObject([0, 0, width_bp, (y1 - y0) * s])
    page.mediabox = box
    page.cropbox = box
    for k in ('/TrimBox', '/BleedBox', '/ArtBox'):
        if k in page:
            del page[k]
    w = PdfWriter()
    w.add_page(page)
    w.pages[0].compress_content_streams()
    w.pdf_header = '%PDF-1.5'         # pdfTeX accepts up to 1.5 without a warning
    w.add_metadata({'/Title': os.path.splitext(os.path.basename(pdf_out))[0],
                    '/Creator': 'python-pptx + LibreOffice (figures/scripts)'})
    with open(pdf_out, 'wb') as f:
        w.write(f)
    return s, (y1 - y0) * s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pptx'); ap.add_argument('pdf'); ap.add_argument('width', nargs='?', type=float)
    ap.add_argument('--overlay')
    a = ap.parse_args()
    overlays = json.loads(open(a.overlay).read()) if a.overlay else []
    with tempfile.TemporaryDirectory() as td:
        raw = os.path.join(td, 'raw.pdf')
        log = export(a.pptx, raw, hide=[o['name'] for o in overlays])
        print(f'{len(log)} sub/superscript runs set to PowerPoint size')
        fonts = embedded_fonts(raw)
        if not all(f.startswith('Arial') for f in fonts):
            sys.exit(f'error: LibreOffice used a font other than Arial ({fonts}); install Arial (regular, bold, '
                     'italic) and Arial Unicode MS where LibreOffice finds them (e.g. ~/.fonts on Linux)')
        if overlays:
            from pptx import Presentation
            prs = Presentation(a.pptx)
            stamped = os.path.join(td, 'stamped.pdf')
            stamp(raw, stamped, overlays, prs.slide_width / 12700, prs.slide_height / 12700)
            raw = stamped
            print(f'{len(overlays)} vector plots stamped in')
        print('embedded fonts:', ', '.join(embedded_fonts(raw)))
        if a.width:
            s, h = fit_width(raw, a.pdf, a.width)
            print(f'page {a.width:.4f} x {h:.4f} pt (scale {s:.6f})')
        else:
            shutil.copy(raw, a.pdf)


if __name__ == '__main__':
    main()
