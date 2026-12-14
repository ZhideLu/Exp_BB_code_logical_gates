#!/usr/bin/env python3
"""Fig. 1d helper: line style and colour of the equivalent logical circuits in a Fig. 1 slide.

    python3 fig1_d_wires.py IN.pptx OUT.pptx --cmpd sng --w 0.75 --color 8a5cb4 --gates
    python3 fig1_d_wires.py IN.pptx OUT.pptx

Sets the outline of every shape named "wire N" inside the groups "circuit ..." of panel d (Trans(H),
Z(u)Trans(S), Auto(x), Auto(x^2), Fold(H); 4 wires each): width (pt), compound type (a:ln/@cmpd: sng, dbl, tri, ...)
and, with --color, the colour (hex). With --gates the gate symbols of the five circuits (stems, controls,
targets, crosses, boxes and their letters) get the same colour; white fills stay white.
"""
import argparse

from pptx import Presentation
from pptx.oxml.ns import qn

E = 12700
GROUP_TYPE = 6
INKS = {'1A1A1A', '000000'}                 # colours of the gates replaced by --gates


def circuits(shapes):
    for sh in shapes:
        if sh.shape_type == GROUP_TYPE:
            if sh.name.startswith('circuit '):
                yield sh
            else:
                yield from circuits(sh.shapes)


def leaves(shapes):
    for sh in shapes:
        if sh.shape_type == GROUP_TYPE:
            yield from leaves(sh.shapes)
        else:
            yield sh


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('inp'); ap.add_argument('out')
    ap.add_argument('--w', type=float, default=2.0, help='line width of the wires (pt), default 2')
    ap.add_argument('--cmpd', default='tri', choices=('sng', 'dbl', 'thickThin', 'thinThick', 'tri'),
                    help='compound type of the wires, default tri')
    ap.add_argument('--color', help='colour of the wires as hex, e.g. 8a5cb4 (default: unchanged)')
    ap.add_argument('--gates', action='store_true', help='give the gates the colour of --color too')
    a = ap.parse_args()
    if a.gates and not a.color:
        raise SystemExit('--gates needs --color')
    color = a.color.lstrip('#').upper() if a.color else None
    prs = Presentation(a.inp)
    circs = list(circuits(prs.slides[0].shapes))
    ws = [sh for c in circs for sh in leaves(c.shapes) if sh.name.startswith('wire ')]
    if len(circs) not in (4, 5) or len(ws) != 4 * len(circs):
        raise SystemExit(f'expected 5 circuits with 20 wires in panel d, found {len(circs)} and {len(ws)}')
    for sh in ws:
        ln = sh._element.spPr.find(qn('a:ln'))
        ln.set('w', str(int(round(a.w * E))))
        if a.cmpd == 'sng':
            ln.attrib.pop('cmpd', None)
        else:
            ln.set('cmpd', a.cmpd)
        if color:
            ln.find(qn('a:solidFill')).find(qn('a:srgbClr')).set('val', color)
    n = 0
    if a.gates:
        for c in circs:
            for sh in leaves(c.shapes):
                if sh.name.startswith('wire '):
                    continue
                for clr in sh._element.iter(qn('a:srgbClr')):
                    if clr.get('val', '').upper() in INKS:
                        clr.set('val', color); n += 1
    prs.save(a.out)
    print(f'{len(ws)} wires: w = {a.w} pt, cmpd = {a.cmpd}' + (f', colour #{color}' if color else '')
          + (f'; {n} gate colours set to #{color}' if a.gates else ''))
    print('wrote', a.out)


if __name__ == '__main__':
    main()
