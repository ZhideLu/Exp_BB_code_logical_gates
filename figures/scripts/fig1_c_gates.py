#!/usr/bin/env python3
"""Fig. 1b helper: recolour the two-qubit CZ gates of the QEC cycle in a Fig. 1 slide.

    python3 fig1_c_gates.py IN.pptx OUT.pptx                 # black (#1a1a1a)
    python3 fig1_c_gates.py IN.pptx OUT.pptx --color e34948  # custom hex colour

Recolours the CZ gates of panel b (groups "layer N: X checks" and "layer N: Z checks" inside "panel b" >
"layers": the stem and its two dots). The registers X, L, R, Z and the labels A_i, B_i above and below
the circuit keep their register colours (red for X checks, green for Z checks).
"""
import argparse
import re

from pptx import Presentation
from pptx.oxml.ns import qn

GROUP_TYPE = 6
CHECKS = re.compile(r'layer \d+: [XZ] checks')


def find(shapes, name):
    for sh in shapes:
        if sh.name == name:
            return sh
        if sh.shape_type == GROUP_TYPE:
            hit = find(sh.shapes, name)
            if hit is not None:
                return hit
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('inp'); ap.add_argument('out')
    ap.add_argument('--color', default='1a1a1a', help='colour as hex (default 1a1a1a)')
    a = ap.parse_args()
    color = a.color.lstrip('#').upper()
    prs = Presentation(a.inp)
    panel_name = 'panel b'
    panel = find(prs.slides[0].shapes, panel_name)
    if panel is None:
        panel_name = 'panel c'
        panel = find(prs.slides[0].shapes, panel_name)
    layers = find(panel.shapes, 'layers') if panel is not None else None
    if layers is None:
        raise SystemExit('no group "panel b" (or "panel c") > "layers"')
    gates = [sh for sh in layers.shapes if sh.shape_type == GROUP_TYPE and CHECKS.fullmatch(sh.name)]
    if len(gates) != 12:
        raise SystemExit(f'expected 12 CZ gates in {panel_name}, found {len(gates)}')
    n = 0
    for g in gates:
        for clr in g._element.iter(qn('a:srgbClr')):
            clr.set('val', color); n += 1
    prs.save(a.out)
    print(f'{len(gates)} CZ gates of {panel_name}: {n} colours set to #{color}')
    print('wrote', a.out)


if __name__ == '__main__':
    main()
