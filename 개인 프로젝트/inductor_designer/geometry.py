"""Rectangular planar spiral layout (top view) for drawing and export."""
from __future__ import annotations

import numpy as np


def spiral_centerline(N: float, L1: float, L2: float, W: float, S: float) -> np.ndarray:
    """Centre-line polyline (mm) of a rectangular spiral, outer corner at (0, 0).

    The trace starts at the outer bottom-left corner and winds inward clockwise
    one side per quarter turn (N is in 0.25 steps, so 4N sides).
    """
    pitch = W + S
    x0, y0 = W / 2, W / 2
    x1, y1 = L1 - W / 2, L2 - W / 2
    pts = [(x0, y0)]
    sides = int(round(N * 4))
    for k in range(sides):
        turn = k // 4
        side = k % 4
        if side == 0:      # up the left edge
            pts.append((x0 + turn * pitch, y1 - turn * pitch))
        elif side == 1:    # right along the top
            pts.append((x1 - turn * pitch, y1 - turn * pitch))
        elif side == 2:    # down the right edge
            pts.append((x1 - turn * pitch, y0 + turn * pitch))
        else:              # left along the bottom, stepping in for the next turn
            pts.append((x0 + (turn + 1) * pitch, y0 + turn * pitch))
    return np.asarray(pts)


def min_clearance(N: float, L1: float, L2: float, W: float, S: float) -> float:
    """Smallest edge-to-edge gap (mm) between non-adjacent parallel trace segments
    of the drawn spiral (inf when there is only one turn's worth of sides).

    The original feasibility rule min(L1, L2) > 2NW + (2N-1)S assumes whole
    turns; with a fractional N the drawing can come closer than S.
    """
    p = spiral_centerline(N, L1, L2, W, S)
    segs = list(zip(p[:-1], p[1:]))
    best = np.inf
    for i, (a, b) in enumerate(segs):
        for c, e in segs[i + 2:]:
            for ax in (0, 1):                       # 0: vertical segments (same x), 1: horizontal
                o = 1 - ax
                if abs(a[ax] - b[ax]) < 1e-12 and abs(c[ax] - e[ax]) < 1e-12:
                    lo = max(min(a[o], b[o]), min(c[o], e[o]))
                    hi = min(max(a[o], b[o]), max(c[o], e[o]))
                    if hi > lo + 1e-9:
                        best = min(best, abs(a[ax] - c[ax]))
    return float(best - W)


def trace_length(N: float, L1: float, L2: float, W: float, S: float) -> float:
    p = spiral_centerline(N, L1, L2, W, S)
    return float(np.sum(np.hypot(*np.diff(p, axis=0).T)))


def spiral_svg(N: float, L1: float, L2: float, W: float, S: float, size_px: int = 360,
               trace: str = "#c97b2a", board: str = "#0f3d2e", label: bool = True) -> str:
    """Self-contained SVG of the spiral on a PCB-coloured board."""
    pad = 0.12 * max(L1, L2)
    scale = size_px / (max(L1, L2) + 2 * pad)
    w_px, h_px = (L1 + 2 * pad) * scale, (L2 + 2 * pad) * scale
    pts = spiral_centerline(N, L1, L2, W, S)
    # SVG y axis points down: flip.
    path = " ".join(f"{'M' if i == 0 else 'L'}{(x + pad) * scale:.2f},{(L2 - y + pad) * scale:.2f}"
                    for i, (x, y) in enumerate(pts))
    port = pts[0]
    end = pts[-1]
    lbl = ""
    if label:
        fs = max(10, size_px / 30)
        lbl = (f'<text x="{w_px / 2:.1f}" y="{fs * 1.1:.1f}" fill="#cfe8dc" font-size="{fs:.1f}" '
               f'text-anchor="middle" font-family="sans-serif">L1 = {L1:g} mm</text>'
               f'<text x="{fs * 1.1:.1f}" y="{h_px / 2:.1f}" fill="#cfe8dc" font-size="{fs:.1f}" '
               f'text-anchor="middle" font-family="sans-serif" transform="rotate(-90 {fs * 1.1:.1f} {h_px / 2:.1f})">'
               f'L2 = {L2:g} mm</text>')
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w_px:.1f} {h_px:.1f}" '
        f'width="100%" style="max-width:{size_px}px" role="img" aria-label="spiral inductor layout">'
        f'<rect width="100%" height="100%" rx="10" fill="{board}"/>'
        f'<rect x="{pad * scale:.2f}" y="{pad * scale:.2f}" width="{L1 * scale:.2f}" height="{L2 * scale:.2f}" '
        f'fill="none" stroke="#5f8f7c" stroke-dasharray="4 4" stroke-width="1"/>'
        f'<path d="{path}" fill="none" stroke="{trace}" stroke-width="{max(W * scale, 1):.2f}" '
        f'stroke-linejoin="miter" stroke-linecap="square"/>'
        f'<circle cx="{(port[0] + pad) * scale:.2f}" cy="{(L2 - port[1] + pad) * scale:.2f}" r="{max(W * scale, 3):.2f}" fill="#f2d16b"/>'
        f'<circle cx="{(end[0] + pad) * scale:.2f}" cy="{(L2 - end[1] + pad) * scale:.2f}" r="{max(W * scale, 3):.2f}" fill="#f2d16b"/>'
        f"{lbl}</svg>"
    )
