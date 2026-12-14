#!/usr/bin/env python3
"""Fig. 4 of the manuscript (Fig4.pdf): shift-automorphism and fold-H logical gates.

    python3 make_fig4_auto_fold.py [outdir]        # default outdir: figures/

Full-width figure (\\textwidth = 508.09 bp) drawn completely in vector matplotlib (Arial embedded):
  a-c  3D-tilted 6x6 chip planes showing the parallel two-step SWAP (length-2 walk) circuits for
       Auto(x) (a), Auto(x^2) (b), and Fold-H (c, followed by H^{\\otimes 18}). Qubit shapes,
       pastel colors, and indices 0-8 follow Fig. 1a; bold dark-gray double-headed arrows indicate
       simultaneous SWAP operations.
  d-f  Reference-normalized gate fidelity across all 16 logical Z-basis (green) and 16 logical
       X-basis (red) input states (0000-1111) for Auto(x) (d), Auto(x^2) (e), and Fold-H (f),
       showing per-input ratios p_{U,alpha}(b) / p_{ref,alpha}(b) with propagated binomial error
       bars, horizontal dashed mean lines (F_U averaged over all 32 inputs), and the corresponding
       per-logical-qubit error eps_g = 1 - F_U^(1/4).

Data
  Exp_reference/decoding_results/{fidelity_exp.json, summary_exp.json}
  Exp_automorphism/decoding_results/{fidelity_exp.json, summary_exp.json}
  Exp_fold/decoding_results/{fidelity_exp.json, summary_exp.json}
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import numpy as np
from common import (
    CAP, ELW, FIGDIR, INK, LABEL_DX, LABEL_DY, REPO, TEXTWIDTH,
    _check_plot_fonts, mt, save_pdf_no_vmargin, setup_mpl,
)
from figlib import FS

REF_FID = REPO / 'Exp_reference/decoding_results/fidelity_exp.json'
REF_SUM = REPO / 'Exp_reference/decoding_results/summary_exp.json'
AUTO_FID = REPO / 'Exp_automorphism/decoding_results/fidelity_exp.json'
AUTO_SUM = REPO / 'Exp_automorphism/decoding_results/summary_exp.json'
FOLD_FID = REPO / 'Exp_fold/decoding_results/fidelity_exp.json'
FOLD_SUM = REPO / 'Exp_fold/decoding_results/summary_exp.json'

# Fig. 1a qubit layout & palette
# 6x6 chip grid: row r in 0..5 (top -> bottom), col c in 0..5 (left -> right)
GRID_LABELS = [
    ['Z2', 'L2', 'Z8', 'L8', 'Z5', 'L5'],
    ['R2', 'X2', 'R8', 'X8', 'R5', 'X5'],
    ['Z1', 'L1', 'Z7', 'L7', 'Z4', 'L4'],
    ['R1', 'X1', 'R7', 'X7', 'R4', 'X4'],
    ['Z0', 'L0', 'Z6', 'L6', 'Z3', 'L3'],
    ['R0', 'X0', 'R6', 'X6', 'R3', 'X3'],
]
QPOS = {lbl: (c, r) for r, row in enumerate(GRID_LABELS) for c, lbl in enumerate(row)}

# Exact Fig. 1a solid palette (shape, fill, edge, text)
QSTYLE = {
    'Z': ('square', '#05CA94', '#05CA94', '#FFFFFF'),
    'X': ('square', '#FD7093', '#FD7093', '#FFFFFF'),
    'L': ('circle', '#0071B3', '#0071B3', '#FFFFFF'),
    'R': ('circle', '#E79E01', '#E79E01', '#FFFFFF'),
}

# Parallel SWAP pairs for each step of the length-2 walks
# Each edge is (qA, qB, detour): detour is None (straight), 'below' (row wraparound), or 'left' (col wraparound).
AUTO_X_STEP1 = [
    ('Z0', 'L0', None), ('Z1', 'L1', None), ('Z2', 'L2', None),
    ('Z3', 'L3', None), ('Z4', 'L4', None), ('Z5', 'L5', None),
    ('Z6', 'L6', None), ('Z7', 'L7', None), ('Z8', 'L8', None),
    ('X0', 'R6', None), ('X6', 'R3', None), ('R0', 'X3', 'below'),
    ('X1', 'R7', None), ('X7', 'R4', None), ('R1', 'X4', 'below'),
    ('X2', 'R8', None), ('X8', 'R5', None), ('R2', 'X5', 'below'),
]
AUTO_X_STEP2 = [
    ('L0', 'Z6', None), ('L6', 'Z3', None), ('Z0', 'L3', 'below'),
    ('L1', 'Z7', None), ('L7', 'Z4', None), ('Z1', 'L4', 'below'),
    ('L2', 'Z8', None), ('L8', 'Z5', None), ('Z2', 'L5', 'below'),
    ('R0', 'X0', None), ('R1', 'X1', None), ('R2', 'X2', None),
    ('R3', 'X3', None), ('R4', 'X4', None), ('R5', 'X5', None),
    ('R6', 'X6', None), ('R7', 'X7', None), ('R8', 'X8', None),
]
# x^2 = x^{-1} reverses the length-2 walk
AUTO_X2_STEP1 = AUTO_X_STEP2
AUTO_X2_STEP2 = AUTO_X_STEP1

FOLD_H_STEP1 = [
    ('Z0', 'L0', None), ('L2', 'Z8', None), ('Z5', 'L5', None),
    ('L6', 'Z3', None), ('Z7', 'L7', None), ('Z1', 'L4', 'below'),
    ('R1', 'X0', None), ('R6', 'X8', None), ('R2', 'X1', None),
    ('R3', 'X5', None), ('R4', 'X3', None), ('R8', 'X7', None),
]
FOLD_H_STEP2 = [
    ('R1', 'Z0', None), ('R2', 'Z1', None), ('Z3', 'R4', None), ('R8', 'Z7', None),
    ('L0', 'X0', None), ('L2', 'X8', None), ('X1', 'L4', None), ('L5', 'X5', None),
    ('L6', 'X3', None), ('L7', 'X7', None),
    ('Z8', 'R6', 'left'), ('Z5', 'R3', 'left'),
]

# style & geometry (pt)
W = TEXTWIDTH                        # 508.0946 bp
# Softened tints of the Fig. 1a Z (#05CA94) and X (#FD7093) hues so black raw dashes stay crisp
BASIS_COLORS = {'Z': '#55DBB6', 'X': '#FD8FAB'}
BASIS_TEXT = {'Z': '#049E74', 'X': '#E24A72'}
SWAP_COLOR = '#334155'               # deep dark slate-gray for bold SWAP arrows
CARD_FACE = '#F6F7F9'
CARD_EDGE = '#D5DCE4'
DIVIDER_COLOR = '#CBD5E1'

# Tilted chip plane parameters (in pt, y pointing UP)
TILT_DEG = 18.0
TILT_TAN = math.tan(math.radians(TILT_DEG))
DX = 11.7                            # horizontal column pitch on tilted plane (pt)
DY = 14.1                            # vertical row pitch on tilted plane (pt)
SY = DX * TILT_TAN                   # upward lift per column (pt)
PAD_U = 0.52                         # left/right plane padding in grid units
PAD_TOP = 0.48                       # top plane padding in grid units
PAD_BOT = 0.78                       # bottom plane padding (room for row-5 wraparound + wider arrowheads)
PLANE_W = (5.0 + 2 * PAD_U) * DX     # ~70.7 pt
PLANE_SIDE_H = (5.0 + PAD_TOP + PAD_BOT) * DY  # ~88.3 pt
PLANE_TOTAL_H = PLANE_SIDE_H + PLANE_W * TILT_TAN  # ~111.2 pt

# Qubit half-sizes in local grid units
Q_RAD_CIRCLE = 0.244                 # radius for L/R circles
Q_HALF_SQ = 0.234                    # half-side for Z/X rounded squares
Q_CORNER_SQ = 0.062                  # corner rounding radius in grid units

INPUTS = [f'{i:04b}' for i in range(16)]
AUTO_X2_LBL = r'Auto($x\mathrm{' + '\u00b2' + r'}$)'


# tilted plane helpers
def _rounded_square_pts(cx, cy, half, corner, n_arc=6):
    """Return local (u, v) polygon vertices for a rounded square centered at (cx, cy)."""
    pts = []
    corners = [
        (cx + half - corner, cy - half + corner, -math.pi / 2, 0.0),
        (cx + half - corner, cy + half - corner, 0.0, math.pi / 2),
        (cx - half + corner, cy + half - corner, math.pi / 2, math.pi),
        (cx - half + corner, cy - half + corner, math.pi, 3 * math.pi / 2),
    ]
    for acx, acy, a0, a1 in corners:
        for t in np.linspace(a0, a1, n_arc):
            pts.append((acx + corner * math.cos(t), acy + corner * math.sin(t)))
    return pts


def _circle_pts(cx, cy, rad, n=28):
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return [(cx + rad * math.cos(a), cy + rad * math.sin(a)) for a in t]


def _q_boundary_offset(qtype, du, dv):
    """Distance from center to qubit boundary in grid units along unit direction (du, dv)."""
    norm = math.hypot(du, dv)
    if norm < 1e-9:
        return 0.0
    ux, uy = du / norm, dv / norm
    if QSTYLE[qtype][0] == 'circle':
        return Q_RAD_CIRCLE
    # Square L-infinity boundary (slightly softened at corners)
    m = max(abs(ux), abs(uy))
    d_sq = Q_HALF_SQ / m
    # Clip by rounded corner envelope slightly
    return min(d_sq, Q_HALF_SQ * 1.28)


def _draw_arrowhead(ax, tip_xy, dir_xy, length=1.85, half_w=1.05, color=SWAP_COLOR, zorder=5):
    """Draw a crisp filled triangular arrowhead whose apex is at tip_xy, pointing along dir_xy."""
    from matplotlib.patches import Polygon
    ux, uy = dir_xy
    n = math.hypot(ux, uy)
    if n < 1e-9:
        return
    ux, uy = ux / n, uy / n
    px, py = -uy, ux
    bx, by = tip_xy[0] - length * ux, tip_xy[1] - length * uy
    verts = [
        tip_xy,
        (bx + half_w * px, by + half_w * py),
        (bx - half_w * px, by - half_w * py),
    ]
    ax.add_patch(Polygon(verts, closed=True, facecolor=color, edgecolor='none', zorder=zorder))


def _draw_chevron_head(ax, tip_xy, dir_xy, length=2.05, half_w=1.45, lw=1.05, color=SWAP_COLOR, zorder=5):
    """Draw an open V-shaped chevron arrowhead (< or >) with crisp apex and rounded barb ends."""
    ux, uy = dir_xy
    n = math.hypot(ux, uy)
    if n < 1e-9:
        return
    ux, uy = ux / n, uy / n
    px, py = -uy, ux
    bx, by = tip_xy[0] - length * ux, tip_xy[1] - length * uy
    w1 = (bx + half_w * px, by + half_w * py)
    w2 = (bx - half_w * px, by - half_w * py)
    ax.plot([w1[0], tip_xy[0], w2[0]], [w1[1], tip_xy[1], w2[1]],
            color=color, lw=lw, solid_capstyle='round', solid_joinstyle='miter', zorder=zorder)


def draw_tilted_plane(ax, x_left, y_bot_left, edges, step_label):
    """Draw one 3D-tilted 6x6 chip plane with bottom-left corner at (x_left, y_bot_left) in pt."""
    from matplotlib.patches import Polygon

    # Origin (u=0, v=0) in pt: top-left grid node
    x0 = x_left + PAD_U * DX
    y0 = y_bot_left + (5.0 + PAD_BOT) * DY + PAD_U * SY

    def proj(u, v):
        return (x0 + u * DX, y0 + u * SY - v * DY)

    # Tilted background card polygon (rounded-look clean parallelogram)
    u_min, u_max = -PAD_U, 5.0 + PAD_U
    v_min, v_max = -PAD_TOP, 5.0 + PAD_BOT
    card_pts = [proj(u_min, v_min), proj(u_max, v_min), proj(u_max, v_max), proj(u_min, v_max)]
    ax.add_patch(Polygon(card_pts, closed=True, facecolor=CARD_FACE, edgecolor=CARD_EDGE, lw=0.75, zorder=1))

    # Tilted step label parallel to top slanted edge (like reference "Layer 1", "Layer 2")
    top_mid = proj(2.5, v_min)
    ax.text(top_mid[0] - 0.6, top_mid[1] + 2.6, step_label, fontsize=7.8, color=INK,
            ha='center', va='bottom', rotation=TILT_DEG, rotation_mode='anchor', zorder=6)

    # Draw refined dark-gray SWAP connectors with open V-chevron double arrowheads (<--->)
    clear_pt = 0.45          # breathing gap from qubit border to chevron apex (pt)
    head_len = 1.62          # chevron arm axial pullback (pt)
    head_hw = 1.12           # chevron half-width (pt; full opening ~2.24 pt)
    shaft_lw = 0.88          # refined dark-gray stroke width (pt)

    for qa, qb, detour in edges:
        ua, va = QPOS[qa]
        ub, vb = QPOS[qb]
        if detour == 'below':
            # Dip cleanly into the alley below row va (= vb)
            pts_uv = [(ua, va), (ua + 0.24, va + 0.47), (ub - 0.24, vb + 0.47), (ub, vb)]
        elif detour == 'left':
            # Detour cleanly into the alley left of column ua (= ub)
            pts_uv = [(ua, va), (ua - 0.47, va + 0.28), (ub - 0.47, vb - 0.28), (ub, vb)]
        else:
            pts_uv = [(ua, va), (ub, vb)]

        # Trim start & end in grid space to exact qubit boundary, then add clear_pt in screen space
        p_xy = [proj(u, v) for u, v in pts_uv]

        # Compute exact boundary point on start qubit along outgoing grid vector
        du0 = pts_uv[1][0] - pts_uv[0][0]
        dv0 = pts_uv[1][1] - pts_uv[0][1]
        d0_norm = math.hypot(du0, dv0)
        b0 = _q_boundary_offset(qa[0], du0, dv0)
        start_b = proj(ua + du0 / d0_norm * b0, va + dv0 / d0_norm * b0)
        # Step clear_pt along projected screen direction away from start qubit
        v0x, v0y = p_xy[1][0] - p_xy[0][0], p_xy[1][1] - p_xy[0][1]
        v0n = math.hypot(v0x, v0y)
        tip_a = (start_b[0] + v0x / v0n * clear_pt, start_b[1] + v0y / v0n * clear_pt)
        shaft_a = (tip_a[0] + v0x / v0n * 0.25, tip_a[1] + v0y / v0n * 0.25)

        # Compute exact boundary point on end qubit along incoming grid vector
        du1 = pts_uv[-2][0] - pts_uv[-1][0]
        dv1 = pts_uv[-2][1] - pts_uv[-1][1]
        d1_norm = math.hypot(du1, dv1)
        b1 = _q_boundary_offset(qb[0], du1, dv1)
        end_b = proj(ub + du1 / d1_norm * b1, vb + dv1 / d1_norm * b1)
        v1x, v1y = p_xy[-2][0] - p_xy[-1][0], p_xy[-2][1] - p_xy[-1][1]
        v1n = math.hypot(v1x, v1y)
        tip_b = (end_b[0] + v1x / v1n * clear_pt, end_b[1] + v1y / v1n * clear_pt)
        shaft_b = (tip_b[0] + v1x / v1n * 0.25, tip_b[1] + v1y / v1n * 0.25)

        # Shaft polyline (at zorder=3 so long-range crossings pass cleanly behind intermediate qubits)
        if len(p_xy) == 2:
            xs = [shaft_a[0], shaft_b[0]]
            ys = [shaft_a[1], shaft_b[1]]
        else:
            xs = [shaft_a[0]] + [p[0] for p in p_xy[1:-1]] + [shaft_b[0]]
            ys = [shaft_a[1]] + [p[1] for p in p_xy[1:-1]] + [shaft_b[1]]
        ax.plot(xs, ys, color=SWAP_COLOR, lw=shaft_lw, solid_capstyle='butt',
                solid_joinstyle='round', zorder=3)

        # Wide open V-chevron arrowheads at both ends
        _draw_chevron_head(ax, tip_a, (-v0x, -v0y), length=head_len, half_w=head_hw,
                           lw=shaft_lw, color=SWAP_COLOR, zorder=5)
        _draw_chevron_head(ax, tip_b, (-v1x, -v1y), length=head_len, half_w=head_hw,
                           lw=shaft_lw, color=SWAP_COLOR, zorder=5)

    # Draw all 36 qubits (sheared circles/rounded squares + Fig. 1a colors + crisp numbers 0-8)
    for r, row in enumerate(GRID_LABELS):
        for c, lbl in enumerate(row):
            qtype, qnum = lbl[0], lbl[1:]
            shape, fill, edge, tcol = QSTYLE[qtype]
            if shape == 'circle':
                uv_pts = _circle_pts(c, r, Q_RAD_CIRCLE)
            else:
                uv_pts = _rounded_square_pts(c, r, Q_HALF_SQ, Q_CORNER_SQ)
            xy_pts = [proj(u, v) for u, v in uv_pts]
            ax.add_patch(Polygon(xy_pts, closed=True, facecolor=fill, edgecolor=edge, lw=0.65, zorder=4))
            cx, cy = proj(c, r)
            ax.text(cx, cy - 0.12, qnum, fontsize=5.0, fontweight='bold', color=tcol,
                    ha='center', va='center', zorder=5)


def _draw_step_arrow(ax, x0, x1, y, color='#475569'):
    """Draw a clean horizontal step-transition arrow from x0 to x1 at height y (pt)."""
    hl, hw = 2.6, 1.55
    ax.plot([x0, x1 - hl * 0.72], [y, y], color=color, lw=1.05, solid_capstyle='butt', zorder=6)
    _draw_arrowhead(ax, (x1, y), (1.0, 0.0), length=hl, half_w=hw, color=color, zorder=6)


def draw_top_circuits(ax, top_h):
    """Draw panels a (Auto(x)), b (Auto(x^2)), c (Fold-H) across full width W."""
    from matplotlib.patches import FancyBboxPatch

    ax.set_xlim(0, W)
    ax.set_ylim(0, top_h)
    ax.axis('off')

    # Horizontal placement across W = 508.09 pt (PLANE_W ≈ 70.67 pt)
    # a: x1=2.0, x2=80.2 -> ends 150.9 | div 156.5 | b: x1=162.0, x2=240.2 -> ends 310.9 | div 316.5 |
    # c: x1=322.0, x2=400.2 -> ends 470.9 | arrow -> 479.3 | H^⊗18 box 480.6..505.6 (2.5 pt right margin)
    inner_gap = 7.5
    group_specs = [
        ('a', mt('Auto($x$)'), 2.0, AUTO_X_STEP1, AUTO_X_STEP2, False),
        ('b', AUTO_X2_LBL, 162.0, AUTO_X2_STEP1, AUTO_X2_STEP2, False),
        ('c', mt('Fold-$H$'), 322.0, FOLD_H_STEP1, FOLD_H_STEP2, True),
    ]
    y_bot = 31.8
    title_y = top_h - 10.5
    letter_y = top_h - 10.5

    # Vertical dashed dividers between a|b and b|c
    for xdiv in (156.5, 316.5):
        ax.plot([xdiv, xdiv], [y_bot + 2.0, top_h - 2.0], color=DIVIDER_COLOR, lw=0.75,
                ls=(0, (3.0, 2.5)), zorder=0)

    for letter, title, x_start, edges1, edges2, has_h18 in group_specs:
        x1 = x_start
        x2 = x1 + PLANE_W + inner_gap
        draw_tilted_plane(ax, x1, y_bot, edges1, 'Step 1')
        draw_tilted_plane(ax, x2, y_bot, edges2, 'Step 2')

        # Clean step transition arrow between Step 1 and Step 2
        ymid = y_bot + PLANE_TOTAL_H * 0.50
        _draw_step_arrow(ax, x1 + PLANE_W + 1.0, x2 - 1.0, ymid)

        # Panel letter & group title
        ax.text(x_start + 2.0, letter_y, letter, fontsize=FS, fontweight='bold', color=INK,
                ha='left', va='baseline')
        cx_title = x1 + PLANE_W + inner_gap / 2.0 if not has_h18 else (x1 + 505.6) / 2.0
        ax.text(cx_title, title_y, title, fontsize=FS, color=INK, ha='center', va='baseline')

        if has_h18:
            # Clean arrow + H^{\otimes 18} rounded box to the right of Step 2 (matching Fig. 1d)
            x_arr0 = x2 + PLANE_W + 1.2
            x_arr1 = x_arr0 + 7.2
            _draw_step_arrow(ax, x_arr0, x_arr1, ymid)
            bw, bh = 25.0, 15.0
            bx = x_arr1 + 1.3
            by = ymid - bh / 2.0
            ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle='round,pad=0,rounding_size=2.2',
                                        facecolor='#FFFFFF', edgecolor='#475569', lw=0.75, zorder=5))
            ax.text(bx + 7.2, ymid - 0.3, 'H', fontsize=8.4, style='italic', color=INK,
                    ha='center', va='center', zorder=6)
            ax.text(bx + 10.4, ymid + 1.8, '\u229718', fontsize=5.6, color=INK,
                    ha='left', va='center', zorder=6)

    # Combined single-row key strip between a-c and d-f:
    #   Left:  [Z basis input  X basis input  --- Mean]   |   Right:  <---> = [x-x SWAP] = [3-CZ + H]
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Patch, Rectangle

    y_line_top = 28.6
    y_line_bot = 0.8
    cy = 0.5 * (y_line_top + y_line_bot)   # 14.7 pt, centered between the two framing hairlines
    dy_w = 12.5
    y_hi, y_lo = cy + dy_w / 2.0, cy - dy_w / 2.0
    arr_w = 20.0
    eq_gap = 7.5
    swap_w = 20.0
    box_s = 8.8
    box_hs = box_s / 2.0
    step_dx = 10.9          # uniform H <-> CZ center-to-center spacing (pt)
    lead = 6.0
    circ_w = 2.0 * (lead + box_hs) + 6.0 * step_dx  # 86.2 pt
    total_w = arr_w + 2.0 * eq_gap + swap_w + 2.0 * eq_gap + circ_w  # 156.2 pt

    # Left key: shared bar-chart legend for panels d-f (measure exact rendered width so the pair centers cleanly)
    leg_y_frac = (cy - 0.45) / top_h       # -0.45 pt optical alignment (descenders in "input") with <---> midline
    leg = ax.legend(
        [Patch(color=BASIS_COLORS['Z'], lw=0), Patch(color=BASIS_COLORS['X'], lw=0),
         Line2D([], [], color=MEAN_LINE_COLOR, lw=1.0, ls=(0, (3.2, 1.8)))],
        [mt('$Z$ basis input'), mt('$X$ basis input'), 'Mean'],
        loc='center left', bbox_to_anchor=(0.0, leg_y_frac), ncol=3,
        frameon=False, handlelength=1.4, handletextpad=0.45, columnspacing=1.5,
        fontsize=8.5, borderpad=0.0, borderaxespad=0.0,
    )
    ax.figure.canvas.draw()
    bb = leg.get_window_extent(ax.figure.canvas.get_renderer())
    (lx0, _), (lx1, _) = ax.transData.inverted().transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
    leg_w = lx1 - lx0

    pair_gap = 38.0                        # symmetrical horizontal gap (19 pt on each side of vertical separator)
    x_leg_l = (W - (leg_w + pair_gap + total_w)) / 2.0
    x_sep = x_leg_l + leg_w + pair_gap / 2.0
    x0 = x_leg_l + leg_w + pair_gap
    leg.set_bbox_to_anchor((x_leg_l / W, leg_y_frac), transform=ax.transAxes)

    # Subtle vertical separator between the d-f legend (left) and the a-c SWAP decomposition (right)
    ax.plot([x_sep, x_sep], [cy - 7.5, cy + 7.5], color=DIVIDER_COLOR, lw=0.75, zorder=1)

    # 1. Double-headed open-chevron SWAP arrow (<--->) matching panels a-c
    x_arr_l, x_arr_r = x0, x0 + arr_w
    leg_hl, leg_hw, leg_lw = 2.7, 1.85, 1.05
    ax.plot([x_arr_l + 0.25, x_arr_r - 0.25], [cy, cy],
            color=SWAP_COLOR, lw=leg_lw, solid_capstyle='butt', zorder=4)
    _draw_chevron_head(ax, (x_arr_l, cy), (-1, 0), length=leg_hl, half_w=leg_hw, lw=leg_lw,
                       color=SWAP_COLOR, zorder=5)
    _draw_chevron_head(ax, (x_arr_r, cy), (1, 0), length=leg_hl, half_w=leg_hw, lw=leg_lw,
                       color=SWAP_COLOR, zorder=5)

    # First '='
    x_eq1 = x_arr_r + eq_gap
    ax.text(x_eq1, cy, '=', fontsize=9.0, color=INK, ha='center', va='center', zorder=5)

    # 2. Standard 2-qubit SWAP circuit symbol (x---x)
    x_s0 = x_eq1 + eq_gap
    x_s1 = x_s0 + swap_w
    x_sm = (x_s0 + x_s1) / 2.0
    wire_lw = 0.80
    for yw in (y_hi, y_lo):
        ax.plot([x_s0, x_s1], [yw, yw], color=INK, lw=wire_lw, solid_capstyle='butt', zorder=2)
    ax.plot([x_sm, x_sm], [y_lo, y_hi], color=INK, lw=0.85, solid_capstyle='butt', zorder=3)
    rx = 2.35
    for yw in (y_hi, y_lo):
        ax.plot([x_sm - rx, x_sm + rx], [yw - rx, yw + rx], color=INK, lw=0.90, solid_capstyle='round', zorder=4)
        ax.plot([x_sm - rx, x_sm + rx], [yw + rx, yw - rx], color=INK, lw=0.90, solid_capstyle='round', zorder=4)

    # Second '='
    x_eq2 = x_s1 + eq_gap
    ax.text(x_eq2, cy, '=', fontsize=9.0, color=INK, ha='center', va='center', zorder=5)

    # 3. Hardware decomposition: [H_lo] - CZ - [H_hi, H_lo] - CZ - [H_hi, H_lo] - CZ - [H_lo]
    x_c0 = x_eq2 + eq_gap
    x_c1 = x_c0 + circ_w
    for yw in (y_hi, y_lo):
        ax.plot([x_c0, x_c1], [yw, yw], color=INK, lw=wire_lw, solid_capstyle='butt', zorder=2)

    x_layers = [x_c0 + lead + box_hs + k * step_dx for k in range(7)]
    # Three CZ gates at layers 1, 3, 5
    for k in (1, 3, 5):
        xc = x_layers[k]
        ax.plot([xc, xc], [y_lo, y_hi], color=INK, lw=0.85, solid_capstyle='butt', zorder=3)
        for yw in (y_hi, y_lo):
            ax.add_patch(Circle((xc, yw), radius=1.55, facecolor=INK, edgecolor='none', zorder=4))
    # Hadamard boxes at layers 0 (lower), 2 (both), 4 (both), 6 (lower)
    h_positions = [
        (x_layers[0], y_lo),
        (x_layers[2], y_hi), (x_layers[2], y_lo),
        (x_layers[4], y_hi), (x_layers[4], y_lo),
        (x_layers[6], y_lo),
    ]
    for xh, yh in h_positions:
        ax.add_patch(Rectangle((xh - box_hs, yh - box_hs), box_s, box_s,
                               facecolor='#FFFFFF', edgecolor=INK, lw=0.75, zorder=4))
        ax.text(xh - 0.15, yh - 0.15, 'H', fontsize=7.6, style='italic', color=INK,
                ha='center', va='center', zorder=5)

    # Subtle horizontal hairlines framing the shared key strip between top circuits (a-c) and bottom benchmarks (d-f)
    for yh in (y_line_top, y_line_bot):
        ax.plot([2.0, W - 2.0], [yh, yh], color='#E2E8F0', lw=0.65, zorder=0)


# data loading
def load_16_inputs():
    """Return dict gate -> {'Z': {'norm', 'err'}, 'X': ..., 'F_gate', 'F_gate_err', 'eps_g', 'eps_g_err'}
    for Auto(x), Auto(x^2), and Fold-H, normalized per input state against the matching Reference state."""
    ref_f = json.loads(REF_FID.read_text())['gates']['ref']
    auto_f = json.loads(AUTO_FID.read_text())['gates']
    fold_f = json.loads(FOLD_FID.read_text())['gates']
    for k in ('F_Z', 'F_X'):
        assert auto_f['ref'][k] == fold_f['ref'][k] == ref_f[k]

    ref_s = json.loads(REF_SUM.read_text())
    auto_s = json.loads(AUTO_SUM.read_text())
    fold_s = json.loads(FOLD_SUM.read_text())
    all_sum = {**ref_s, **auto_s, **fold_s}
    all_fid = {'auto_x': auto_f['auto_x'], 'auto_x2': auto_f['auto_x2'], 'fold_H': fold_f['fold_H']}

    out = {}
    for gname, fd in all_fid.items():
        out[gname] = {}
        all_ratios, all_vars = [], []
        for basis in ('Z', 'X'):
            srec_g = all_sum[f'{gname}_{basis}']['per_input']
            srec_r = all_sum[f'ref_{basis}']['per_input']
            ratios, errs = [], []
            for b in INPUTS:
                sg, ok_g, _ = srec_g[b]
                sr, ok_r, _ = srec_r[b]
                pg, pr = ok_g / sg, ok_r / sr
                eg = math.sqrt(pg * (1.0 - pg) / sg)
                er = math.sqrt(pr * (1.0 - pr) / sr)
                r = pg / pr
                err_r = r * math.hypot(eg / pg, er / pr)
                assert abs(r - fd[f'per_input_norm_{basis}'][b]) < 1e-6
                assert abs(err_r - fd[f'per_input_norm_err_{basis}'][b]) < 1e-6
                ratios.append(r)
                errs.append(err_r)
                all_ratios.append(r)
                all_vars.append(err_r ** 2)
            out[gname][basis] = {
                'norm': np.array(ratios),
                'err': np.array(errs),
            }
        f_gate = float(np.mean(all_ratios))
        f_gate_err = float(np.sqrt(np.sum(all_vars)) / len(all_ratios))
        eps_g = 1.0 - f_gate ** 0.25
        eps_g_err = f_gate_err / 4.0 * f_gate ** -0.75
        assert abs(f_gate - fd['F_gate']) < 1e-6
        assert abs(eps_g - fd['Delta_per_qubit']) < 1e-6
        out[gname]['F_gate'] = f_gate
        out[gname]['F_gate_err'] = f_gate_err
        out[gname]['eps_g'] = eps_g
        out[gname]['eps_g_err'] = eps_g_err
    return out


# bottom 1x3 panels
MEAN_LINE_COLOR = '#c0392b'


def plot_16_panel(ax, gdata, title, show_ylabel):
    for side in ('top', 'right', 'left', 'bottom'):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(INK)
        ax.spines[side].set_linewidth(0.75)

    x = np.arange(16)
    bw = 0.37
    for k, basis in enumerate(('Z', 'X')):
        d = gdata[basis]
        xs = x + (k - 0.5) * (bw + 0.03)
        ax.bar(xs, d['norm'], bw, yerr=d['err'], color=BASIS_COLORS[basis],
               capsize=0.75, error_kw=dict(lw=0.6, capthick=0.6, ecolor=INK), zorder=2)

    # Mean normalized gate fidelity across all 32 logical basis inputs
    ax.axhline(gdata['F_gate'], color=MEAN_LINE_COLOR, lw=1.0, ls=(0, (3.2, 1.8)), zorder=4)

    ax.set_xlim(-0.65, 15.65)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticks(x)
    ax.tick_params(axis='x', length=0, pad=2.2)
    ax.tick_params(axis='y', colors=INK)

    if show_ylabel:
        ax.set_ylabel('Logical gate fidelity', labelpad=3.0)
    else:
        ax.tick_params(axis='y', labelleft=False)

    ax.set_xticklabels(INPUTS, rotation=90, fontsize=6.9)
    ax.set_xlabel('Logical input state', labelpad=3.0)

    # Panel title centered above axes
    ax.set_title(title, fontsize=FS, pad=3.5, color=INK)

    # Per-logical-qubit error tucked cleanly in the upper-right whitespace
    eps_pct = 100.0 * gdata['eps_g']
    # Use U+03F5 (lunate epsilon ϵ, native in Arial Italic) to match LaTeX \epsilon in main text
    ax.text(0.975, 0.945, mt(f'$\u03f5_{{\\rm g}}$ = {eps_pct:.2f}%'),
            transform=ax.transAxes, ha='right', va='top', fontsize=8.0, color=INK, zorder=6)


# build
def build(outdir=None):
    setup_mpl()
    import matplotlib.pyplot as plt

    data = load_16_inputs()

    # Vertical stack (pt, top to bottom): top 1x3 circuits (a-c) + single-row key strip + bottom 1x3 bar charts (d-f)
    top_h = 162.8            # panels a, b, c + shared key strip (d-f legend on left | a-c SWAP decomposition on right)
    title_pad = 15.2         # space above bar-plot row for panel letters & titles
    row_h = 96.0             # height of each bar-plot axes (1x3)
    bot_pad = 35.0           # rotated 0000-1111 ticks + 'Logical input state'
    H = top_h + title_pad + row_h + bot_pad

    fig = plt.figure(figsize=(W / 72.0, H / 72.0))

    # Top full-width schematic axes (a, b, c) and combined single-row key strip
    ax_top = fig.add_axes([0.0, (H - top_h) / H, 1.0, top_h / H])
    draw_top_circuits(ax_top, top_h)

    # Bottom 1x3 axes geometry (d: Auto(x), e: Auto(x^2), f: Fold-H — aligned beneath a, b, c)
    ml, mr, cgap = 35.0, 4.0, 9.0
    aw = (W - ml - mr - 2.0 * cgap) / 3.0
    y0 = bot_pad

    panels = [
        ('d', 'auto_x', mt('Auto($x$)'), ml, True),
        ('e', 'auto_x2', AUTO_X2_LBL, ml + aw + cgap, False),
        ('f', 'fold_H', mt('Fold-$H$'), ml + 2.0 * (aw + cgap), False),
    ]

    for letter, gkey, title, x0, show_y in panels:
        ax = fig.add_axes([x0 / W, y0 / H, aw / W, row_h / H])
        plot_16_panel(ax, data[gkey], title, show_ylabel=show_y)
        # Bold panel letter aligned with axes top title baseline
        lx = (LABEL_DX if show_y else x0 - 2.0) / W
        ly = (y0 + row_h + 4.8) / H
        fig.text(lx, ly, letter, fontsize=FS, fontweight='bold', color=INK, ha='left', va='baseline')

    outdir = Path(outdir or FIGDIR)
    outdir.mkdir(parents=True, exist_ok=True)
    pdf = outdir / 'Fig4.pdf'
    save_pdf_no_vmargin(fig, pdf)
    plt.close(fig)
    _check_plot_fonts(pdf)
    print(f'wrote {pdf} ({W:.2f} x {H:.2f} pt before v-crop)')
    return pdf


if __name__ == '__main__':
    build(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
