"""Small drawing layer on top of python-pptx.

All coordinates are in points (1/72 in) with the origin at the top-left corner of the slide.
Every shape carries an explicit fill and line and no theme style (hence no shadow), so that
PowerPoint and LibreOffice draw it identically.  Text boxes have zero insets, no autofit and
explicit Arial runs.  Arrow heads are drawn as filled triangles, because the two programs size
line-end arrow heads differently.
"""
import math
import os
from pathlib import Path

EMU_PER_PT = 12700
FS = 9.0                            # text size (pt) of all figures
_PPTX_LOADED = False


def _load_pptx():
    """Lazy-load python-pptx and lxml only when building PowerPoint slides (`Fig`), so pure-Matplotlib
    figure scripts (`make_fig2_memory.py`, `make_fig4_auto_fold.py`, `make_fig5_entangled_states.py`)
    can import `FS`, `font_path`, and `text_width` without requiring `python-pptx` or `lxml`."""
    global _PPTX_LOADED, etree, Presentation, RT, Part, PackURI, RGBColor
    global MSO_CONNECTOR, MSO_SHAPE, MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN, qn, Emu, Pt
    if _PPTX_LOADED:
        return
    from lxml import etree as _etree
    from pptx import Presentation as _Presentation
    from pptx.dml.color import RGBColor as _RGBColor
    from pptx.enum.shapes import MSO_CONNECTOR as _MSO_CONNECTOR, MSO_SHAPE as _MSO_SHAPE
    from pptx.enum.text import (MSO_ANCHOR as _MSO_ANCHOR, MSO_AUTO_SIZE as _MSO_AUTO_SIZE,
                                PP_ALIGN as _PP_ALIGN)
    from pptx.opc.constants import RELATIONSHIP_TYPE as _RT
    from pptx.opc.package import Part as _Part
    from pptx.opc.packuri import PackURI as _PackURI
    from pptx.oxml.ns import qn as _qn
    from pptx.util import Emu as _Emu, Pt as _Pt

    etree, Presentation, RT, Part, PackURI = _etree, _Presentation, _RT, _Part, _PackURI
    RGBColor, MSO_CONNECTOR, MSO_SHAPE = _RGBColor, _MSO_CONNECTOR, _MSO_SHAPE
    MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN = _MSO_ANCHOR, _MSO_AUTO_SIZE, _PP_ALIGN
    qn, Emu, Pt = _qn, _Emu, _Pt
    _PPTX_LOADED = True


def E(v):
    _load_pptx()
    return Emu(int(round(v * EMU_PER_PT)))


def _rgb(c):
    _load_pptx()
    return RGBColor.from_string(c.lstrip('#').upper())


# fonts
_FONT_DIRS = [os.environ.get('ARIAL_DIR', ''), str(Path(__file__).resolve().parents[2]),
              '/System/Library/Fonts/Supplemental', '/Library/Fonts',
              os.path.expanduser('~/Library/Fonts'), os.path.expanduser('~/.fonts'),
              os.path.expanduser('~/.local/share/fonts'), '/usr/share/fonts/truetype/msttcorefonts',
              'C:/Windows/Fonts']
_ARIAL_FILES = {'r': ('Arial.ttf', 'arial.ttf'), 'b': ('Arial Bold.ttf', 'arialbd.ttf'),
                'i': ('Arial Italic.ttf', 'ariali.ttf'), 'bi': ('Arial Bold Italic.ttf', 'arialbi.ttf'),
                'uni': ('Arial Unicode.ttf', 'ARIALUNI.TTF', 'arialuni.ttf', 'Arial Unicode MS.ttf',
                        'ArialUnicodeMS-subset.ttf')}


def font_path(style='r'):
    for d in _FONT_DIRS:
        for name in _ARIAL_FILES[style]:
            p = Path(d) / name
            if d and p.is_file():
                return str(p)
    raise FileNotFoundError(f'Arial ({style}) not found; set ARIAL_DIR to the folder with Arial*.ttf')


_TT = {}


def _tt(style):
    if style not in _TT:
        from fontTools.ttLib import TTFont
        _TT[style] = TTFont(font_path(style))
    return _TT[style]


def text_width(text, size=FS, style='r'):
    """Advance width (pt) of a string in Arial (no kerning)."""
    try:
        f = _tt(style)
        cmap, hm, upm = f.getBestCmap(), f['hmtx'].metrics, f['head'].unitsPerEm
        return sum(hm[cmap[ord(ch)]][0] for ch in text) * size / upm
    except ImportError:
        from matplotlib import ft2font
        flags = getattr(getattr(ft2font, 'LoadFlags', None), 'NO_HINTING', getattr(ft2font, 'LOAD_NO_HINTING', 2))
        ft = ft2font.FT2Font(font_path(style))
        ft.set_size(size, 72)
        return sum(ft.load_char(ord(ch), flags=flags).linearHoriAdvance / 65536.0 for ch in text)


# slide
class Fig:
    FONT = 'Arial'

    def __init__(self, W, H):
        _load_pptx()
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = E(W), E(H)
        self.slide = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        self.W, self.H = W, H
        self._stack = [self.slide.shapes]
        self.overlays = []      # vector plots to be stamped into the exported PDF (see pptx2pdf.py)

    # groups ------------------------------------------------------------------
    @property
    def shapes(self):
        return self._stack[-1]

    def begin_group(self, name=None):
        g = self.shapes.add_group_shape()
        if name:
            g.name = name
        self._stack.append(g.shapes)
        return g

    def end_group(self):
        self._stack.pop()

    # helpers -----------------------------------------------------------------
    @staticmethod
    def _strip_style(shp):
        st = shp._element.find(qn('p:style'))
        if st is not None:
            shp._element.remove(st)

    @staticmethod
    def _set_line(shp, line, lw, dash=None):
        """dash: None (solid), a preset name ('dash', 'sysDash', 'sysDot', ...) or (dash, space)
        in pt, written as a custom dash pattern (PowerPoint stores it in % of the line width)."""
        if line is None:
            shp.line.fill.background()
            return
        shp.line.color.rgb = _rgb(line)
        shp.line.width = Pt(lw)
        if dash is None:
            return
        ln = shp._element.spPr.find(qn('a:ln'))
        for tag in ('a:prstDash', 'a:custDash'):
            for e in ln.findall(qn(tag)):
                ln.remove(e)
        if isinstance(dash, str):
            d = etree.Element(qn('a:prstDash')); d.set('val', dash)
        else:
            d = etree.Element(qn('a:custDash'))
            ds = etree.SubElement(d, qn('a:ds'))
            ds.set('d', str(int(round(dash[0] / lw * 100000))))
            ds.set('sp', str(int(round(dash[1] / lw * 100000))))
        # schema order inside a:ln: fill, prstDash/custDash, join, headEnd, tailEnd
        fill = None
        for tag in ('a:noFill', 'a:solidFill', 'a:gradFill', 'a:pattFill'):
            fill = ln.find(qn(tag))
            if fill is not None:
                break
        if fill is not None:
            fill.addnext(d)
        else:
            ln.insert(0, d)

    @staticmethod
    def _set_fill(shp, fill):
        if fill is None:
            shp.fill.background()
        else:
            shp.fill.solid(); shp.fill.fore_color.rgb = _rgb(fill)

    def _auto(self, kind, x, y, w, h, fill, line, lw, name=None, dash=None):
        shp = self.shapes.add_shape(kind, E(x), E(y), E(w), E(h))
        self._strip_style(shp)
        self._set_fill(shp, fill)
        self._set_line(shp, line, lw, dash)
        if name:
            shp.name = name
        return shp

    # primitives --------------------------------------------------------------
    def rect(self, x, y, w, h, fill=None, line=None, lw=0.75, r=None, name=None, dash=None):
        """Rectangle; r = corner radius in pt (rounded rectangle)."""
        if r:
            shp = self._auto(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h, fill, line, lw, name, dash)
            shp.adjustments[0] = min(0.5, r / min(w, h))
            return shp
        return self._auto(MSO_SHAPE.RECTANGLE, x, y, w, h, fill, line, lw, name, dash)

    def ellipse(self, cx, cy, rx, ry, fill=None, line=None, lw=0.75, name=None, dash=None):
        return self._auto(MSO_SHAPE.OVAL, cx - rx, cy - ry, 2 * rx, 2 * ry, fill, line, lw, name, dash)

    def circle(self, cx, cy, r, fill=None, line=None, lw=0.5, name=None):
        return self.ellipse(cx, cy, r, r, fill, line, lw, name)

    def line(self, x1, y1, x2, y2, color='#000000', lw=0.75, name=None, dash=None):
        c = self.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, E(x1), E(y1), E(x2), E(y2))
        self._strip_style(c)
        self._set_line(c, color, lw, dash)
        if name:
            c.name = name
        return c

    def path(self, subpaths, fill=None, line=None, lw=0.75, name=None, dash=None):
        """Free-form shape.  subpaths: lists of ('M',x,y), ('L',x,y), ('C',x1,y1,x2,y2,x,y), ('Z',)."""
        xs, ys = [], []
        for sp in subpaths:
            for cmd in sp:
                if cmd[0] in 'MLC':
                    xs += cmd[1::2]; ys += cmd[2::2]
        x0, y0 = min(xs), min(ys)
        w, h = max(max(xs) - x0, 0.01), max(max(ys) - y0, 0.01)
        shp = self.shapes.add_shape(MSO_SHAPE.RECTANGLE, E(x0), E(y0), E(w), E(h))
        self._strip_style(shp)
        spPr = shp._element.spPr
        cust = etree.Element(qn('a:custGeom'))
        for tag in ('a:avLst', 'a:gdLst', 'a:ahLst', 'a:cxnLst'):
            etree.SubElement(cust, qn(tag))
        rc = etree.SubElement(cust, qn('a:rect'))
        for k, v in (('l', 'l'), ('t', 't'), ('r', 'r'), ('b', 'b')):
            rc.set(k, v)
        pl = etree.SubElement(cust, qn('a:pathLst'))
        S = 100.0                                   # path units per pt
        p = etree.SubElement(pl, qn('a:path'))
        p.set('w', str(int(round(w * S)))); p.set('h', str(int(round(h * S))))
        if fill is None:
            p.set('fill', 'none')

        def pt(parent, x, y):
            e = etree.SubElement(parent, qn('a:pt'))
            e.set('x', str(int(round((x - x0) * S)))); e.set('y', str(int(round((y - y0) * S))))

        for sp in subpaths:
            for cmd in sp:
                if cmd[0] == 'M':
                    pt(etree.SubElement(p, qn('a:moveTo')), cmd[1], cmd[2])
                elif cmd[0] == 'L':
                    pt(etree.SubElement(p, qn('a:lnTo')), cmd[1], cmd[2])
                elif cmd[0] == 'C':
                    c = etree.SubElement(p, qn('a:cubicBezTo'))
                    pt(c, cmd[1], cmd[2]); pt(c, cmd[3], cmd[4]); pt(c, cmd[5], cmd[6])
                elif cmd[0] == 'Z':
                    etree.SubElement(p, qn('a:close'))
        spPr.replace(spPr.find(qn('a:prstGeom')), cust)
        self._set_fill(shp, fill)
        self._set_line(shp, line, lw, dash)
        if name:
            shp.name = name
        return shp

    def polygon(self, pts, fill=None, line=None, lw=0.75, name=None, dash=None):
        cmds = [('M',) + tuple(pts[0])] + [('L',) + tuple(q) for q in pts[1:]] + [('Z',)]
        return self.path([cmds], fill, line, lw, name, dash)

    def polyline(self, pts, color='#000000', lw=0.75, name=None, dash=None):
        """Open polyline (no fill)."""
        cmds = [('M',) + tuple(pts[0])] + [('L',) + tuple(q) for q in pts[1:]]
        return self.path([cmds], None, color, lw, name, dash)

    def head(self, x, y, angle_deg, color='#000000', head_len=4.5, head_w=3.6, name='arrow head'):
        """Filled arrow head with its tip at (x, y), pointing along angle_deg (0 = +x, 90 = down)."""
        a = math.radians(angle_deg)
        ux, uy = math.cos(a), math.sin(a)
        bx, by = x - ux * head_len, y - uy * head_len
        nx, ny = -uy, ux
        return self.polygon([(x, y), (bx + nx * head_w / 2, by + ny * head_w / 2),
                             (bx - nx * head_w / 2, by - ny * head_w / 2)], fill=color, line=None, name=name)

    def arrow(self, x1, y1, x2, y2, color='#000000', lw=0.75, head_len=4.5, head_w=3.6, name='arrow'):
        g = self.begin_group(name)
        L = math.hypot(x2 - x1, y2 - y1)
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        self.line(x1, y1, x2 - ux * (head_len - 0.3), y2 - uy * (head_len - 0.3), color, lw, name='shaft')
        self.head(x2, y2, math.degrees(math.atan2(uy, ux)), color, head_len, head_w)
        self.end_group()
        return g

    # text --------------------------------------------------------------------
    def text(self, x, y, w, h, runs, align='l', anchor='t', size=FS, color='#000000', name=None):
        """runs: str | list of runs | list of paragraphs (each a list of runs).
        A run is (text, style) with style keys b, i, c (color), sub, sup, sz, font, spc (pt)."""
        tb = self.shapes.add_textbox(E(x), E(y), E(w), E(h))
        if name:
            tb.name = name
        tf = tb.text_frame
        tf.word_wrap = True
        tf.auto_size = MSO_AUTO_SIZE.NONE
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = {'t': MSO_ANCHOR.TOP, 'm': MSO_ANCHOR.MIDDLE, 'b': MSO_ANCHOR.BOTTOM}[anchor]
        bodyPr = tf._txBody.find(qn('a:bodyPr'))
        for child in list(bodyPr):
            bodyPr.remove(child)
        etree.SubElement(bodyPr, qn('a:noAutofit'))
        if isinstance(runs, str):
            runs = [[(runs, {})]]
        elif runs and isinstance(runs[0], tuple):
            runs = [runs]
        for k, par in enumerate(runs):
            p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
            p.alignment = {'l': PP_ALIGN.LEFT, 'c': PP_ALIGN.CENTER, 'r': PP_ALIGN.RIGHT}[align]
            p.space_before = Pt(0); p.space_after = Pt(0)
            for txt, st in par:
                r = p.add_run(); r.text = txt
                f = r.font
                f.size = Pt(st.get('sz', size))
                f.bold = bool(st.get('b', False))
                f.italic = bool(st.get('i', False))
                f.color.rgb = _rgb(st.get('c', color))
                rPr = r._r.get_or_add_rPr()
                rPr.set('lang', 'en-US')
                if st.get('sub'):
                    rPr.set('baseline', '-25000')
                if st.get('sup'):
                    rPr.set('baseline', '30000')
                if st.get('spc') is not None:
                    rPr.set('spc', str(int(round(st['spc'] * 100))))
                fam = st.get('font', self.FONT)
                for tag in ('a:latin', 'a:ea', 'a:cs'):
                    etree.SubElement(rPr, qn(tag)).set('typeface', fam)
            endp = etree.SubElement(p._p, qn('a:endParaRPr'))
            endp.set('lang', 'en-US'); endp.set('sz', str(int(size * 100)))
        return tb

    # pictures ----------------------------------------------------------------
    def picture(self, png, x, y, w, h, svg=None, name=None):
        """Picture at (x, y) of size w x h pt.  With svg, the SVG is the picture PowerPoint (2016+)
        and LibreOffice draw (vector); the PNG is the fallback for older readers."""
        pic = self.shapes.add_picture(str(png), E(x), E(y), E(w), E(h))
        if name:
            pic.name = name
        if svg is not None:
            self._n_svg = getattr(self, '_n_svg', 0) + 1
            part = Part(PackURI(f'/ppt/media/plot{self._n_svg}.svg'), 'image/svg+xml', self.prs.part.package,
                        Path(svg).read_bytes())
            rId = self.slide.part.relate_to(part, RT.IMAGE)
            blip = pic._element.find('.//' + qn('a:blip'))
            ext_lst = blip.find(qn('a:extLst'))
            if ext_lst is None:
                ext_lst = etree.SubElement(blip, qn('a:extLst'))
            ext = etree.SubElement(ext_lst, qn('a:ext'))
            ext.set('uri', '{96DAC541-7B7A-43D3-8B79-37D633B846F1}')
            asvg = 'http://schemas.microsoft.com/office/drawing/2016/SVG/main'
            sb = etree.SubElement(ext, '{%s}svgBlip' % asvg, nsmap={'asvg': asvg})
            sb.set(qn('r:embed'), rId)
        return pic

    def save(self, path):
        self.prs.save(str(path))
