"""2.5D (isometric) digital twin of the building's water system, drawn as a standalone SVG.

Scene (world units, z up): ground slab, apartment block, reservoir -> check valve -> pump -> pressure tank -> riser.
The diagnosed part glows red: leak = dripping branch pipe + puddle, check valve = valve, tank fault = pressure tank.
Returned as an <img> data URI because Streamlit's HTML sanitizer strips inline <svg>.
"""

from __future__ import annotations

import base64
import math

S = 21.0          # px per world unit
C30 = math.cos(math.radians(30))
K_RX, K_RY = math.sqrt(2) * C30, math.sqrt(2) * 0.5   # circle radius -> iso ellipse radii


def _fmt(v: float) -> str:
    return f"{v:.1f}"


class Iso:
    def __init__(self, ox: float, oy: float):
        self.ox, self.oy = ox, oy

    def p(self, x, y, z=0.0):
        return self.ox + (x - y) * C30 * S, self.oy + (x + y) * 0.5 * S - z * S

    def poly(self, pts, fill, stroke="none", extra=""):
        d = " ".join(f"{_fmt(a)},{_fmt(b)}" for a, b in (self.p(*q) for q in pts))
        return f'<polygon points="{d}" fill="{fill}" stroke="{stroke}" stroke-width=".8" stroke-linejoin="round" {extra}/>'

    def line(self, pts, stroke, width, extra=""):
        d = " ".join(("M" if i == 0 else "L") + f"{_fmt(a)} {_fmt(b)}" for i, (a, b) in enumerate(self.p(*q) for q in pts))
        return (f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{width}" stroke-linecap="round" '
                f'stroke-linejoin="round" {extra}/>')

    def box(self, x0, y0, z0, dx, dy, dz, top, left, right, stroke="none"):
        x1, y1, z1 = x0 + dx, y0 + dy, z0 + dz
        return (self.poly([(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)], left, stroke)
                + self.poly([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], right, stroke)
                + self.poly([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], top, stroke))

    def cylinder(self, x, y, z0, r, h, grad_id, top, stroke, extra=""):
        cx, cb = self.p(x, y, z0)
        _, ct = self.p(x, y, z0 + h)
        rx, ry = K_RX * r * S, K_RY * r * S
        return (f'<g {extra}><ellipse cx="{_fmt(cx)}" cy="{_fmt(cb)}" rx="{_fmt(rx)}" ry="{_fmt(ry)}" fill="url(#{grad_id})" '
                f'stroke="{stroke}" stroke-width=".8"/>'
                f'<rect x="{_fmt(cx - rx)}" y="{_fmt(ct)}" width="{_fmt(2 * rx)}" height="{_fmt(cb - ct)}" fill="url(#{grad_id})"/>'
                f'<path d="M{_fmt(cx - rx)} {_fmt(ct)} V{_fmt(cb)} M{_fmt(cx + rx)} {_fmt(ct)} V{_fmt(cb)}" stroke="{stroke}" stroke-width=".8"/>'
                f'<ellipse cx="{_fmt(cx)}" cy="{_fmt(ct)}" rx="{_fmt(rx)}" ry="{_fmt(ry)}" fill="{top}" stroke="{stroke}" stroke-width=".8"/></g>')

    def ring(self, x, y, z, r, color, cls="pulse"):
        cx, cy = self.p(x, y, z)
        return (f'<ellipse class="{cls}" cx="{_fmt(cx)}" cy="{_fmt(cy)}" rx="{_fmt(K_RX * r * S)}" ry="{_fmt(K_RY * r * S)}" '
                f'fill="none" stroke="{color}" stroke-width="2"/>')


def _label(x, y, text, ink, bg, line, anchor="middle", size=10.5, weight=500, color=None):
    w = len(text) * size * 0.56 + 12
    x0 = x - w / 2 if anchor == "middle" else (x - w if anchor == "end" else x)
    return (f'<rect x="{_fmt(x0)}" y="{_fmt(y - size - 1)}" width="{_fmt(w)}" height="{_fmt(size + 8)}" rx="{_fmt((size + 8) / 2)}" '
            f'fill="{bg}" stroke="{line}" stroke-width=".8" opacity=".94"/>'
            f'<text x="{_fmt(x0 + w / 2)}" y="{_fmt(y + 2.5)}" text-anchor="middle" font-size="{size}" font-weight="{weight}" '
            f'fill="{color or ink}">{text}</text>')


def twin_svg(p: dict, dark: bool, n_apartments: int, tank_l: float, diag: str, alarm: bool,
             night_starts: int, leak_lph: float, leak_text: str) -> str:
    floors = max(3, min(5, round(n_apartments / 7)))
    fh = 0.95
    H = floors * fh + 0.25
    bx0, by0, bdx, bdy = 4.7, 0.5, 4.4, 3.5
    by1 = by0 + bdy
    bad = p["red"]
    water = p["accent"]
    leak, valve_bad, tank_bad = alarm and diag == "leak", alarm and diag == "check_valve", alarm and diag == "tank_fault"

    if dark:
        slab_top, slab_l, slab_r = "#12263A", "#0C1B2A", "#091522"
        b_top, b_left, b_right = "#22405E", "#18304A", "#112539"
        win_off, win_on = "#0D1C2C", "#FFD27A"
        eq_top, eq_l, eq_r = "#2A4A6A", "#1C3550", "#142A40"
        stroke = "rgba(160,200,235,.22)"
    else:
        slab_top, slab_l, slab_r = "#E7EEF5", "#D4DFEA", "#C5D3E1"
        b_top, b_left, b_right = "#FFFFFF", "#EEF3F8", "#DCE6F0"
        win_off, win_on = "#C9DDEE", "#FFD98A"
        eq_top, eq_l, eq_r = "#FFFFFF", "#E3ECF5", "#D0DCE8"
        stroke = "rgba(40,80,120,.22)"

    # find origin so the scene sits in the viewBox
    probe = Iso(0, 0)
    pts = [probe.p(-1.2, 0, 0), probe.p(10.2, 0, 0), probe.p(-1.2, 7.8, -0.4), probe.p(10.2, 7.8, -0.4),
           probe.p(bx0, by0, H + 0.6), probe.p(bx0 + bdx, by0, H)]
    minx, maxx = min(a for a, _ in pts), max(a for a, _ in pts)
    miny, maxy = min(b for _, b in pts), max(b for _, b in pts)
    pad, top_pad = 8, 30
    iso = Iso(-minx + pad, -miny + pad + top_pad)
    W, Hh = maxx - minx + 2 * pad, maxy - miny + 2 * pad + top_pad

    out = []
    # ground slab + soft shadow under the building
    out.append(iso.box(-1.2, 0, -0.35, 11.4, 7.8, 0.35, slab_top, slab_l, slab_r, stroke))
    sx, sy = iso.p(bx0 + bdx / 2 + 0.4, by0 + bdy / 2 + 0.4, 0)
    out.append(f'<ellipse cx="{_fmt(sx)}" cy="{_fmt(sy)}" rx="{_fmt(4.2 * S)}" ry="{_fmt(2.0 * S)}" fill="url(#shadow)"/>')
    # grid lines on the slab for depth
    for gx in (1.6, 4.4, 7.2):
        out.append(iso.line([(gx, 0, 0), (gx, 7.8, 0)], stroke, .6, 'opacity=".5"'))
    for gy in (2.6, 5.2):
        out.append(iso.line([(-1.2, gy, 0), (10.2, gy, 0)], stroke, .6, 'opacity=".5"'))

    # building
    out.append(iso.box(bx0, by0, 0, bdx, bdy, H, b_top, b_left, b_right, stroke))
    out.append(iso.box(bx0 + 0.25, by0 + 0.25, H, bdx - 0.5, bdy - 0.5, 0.18, b_top, b_left, b_right, stroke))
    seed = n_apartments * 7 + floors
    for i in range(floors):
        z = 0.3 + i * fh
        for j in range(5):  # left (front) face, y = by1
            x = bx0 + 0.35 + j * 0.82
            lit = (seed + i * 5 + j * 3) % 7 == 0
            out.append(iso.poly([(x, by1, z), (x + 0.42, by1, z), (x + 0.42, by1, z + 0.52), (x, by1, z + 0.52)],
                                win_on if lit else win_off, extra=f'opacity="{.9 if lit else 1}"'))
        for j in range(4):  # right face, x = bx0 + bdx
            y = by0 + 0.35 + j * 0.8
            lit = (seed + i * 3 + j * 5) % 6 == 0
            out.append(iso.poly([(bx0 + bdx, y, z), (bx0 + bdx, y + 0.42, z), (bx0 + bdx, y + 0.42, z + 0.52),
                                 (bx0 + bdx, y, z + 0.52)], win_on if lit else win_off))

    # pipes: ground run + riser + floor branches
    pz = 0.32
    ry_ = by1 + 0.22
    rx_ = bx0 + 0.22
    ground = [(0.9, 6.2, pz), (2.15, 6.2, pz), (3.2, 6.2, pz), (3.95, 6.2, pz), (rx_, 6.2, pz), (rx_, ry_, pz)]
    riser = [(rx_, ry_, pz), (rx_, ry_, 0.3 + (floors - 1) * fh + 0.12)]
    branches = [[(rx_, ry_, 0.3 + i * fh - 0.08), (bx0 + bdx - 0.2, ry_, 0.3 + i * fh - 0.08)] for i in range(floors)]
    pipe_main = bad if leak else water
    for seg, col, w in [(ground, water, 3.2), (riser, pipe_main, 3.2)] + [(b, water, 1.8) for b in branches]:
        out.append(iso.line(seg, col, w + 3, 'opacity=".22" filter="url(#gl)"'))
        out.append(iso.line(seg, col, w))
        out.append(iso.line(seg, "#FFFFFF", max(1.0, w - 2), 'class="flow" opacity=".55"'))

    # reservoir (glass with water)
    out.append(iso.cylinder(0.0, 6.2, 0, 0.95, 1.5, "water", "url(#glass)", stroke))
    # check valve
    vx, vy = iso.p(1.5, 6.2, pz)
    vcol = bad if valve_bad else p["muted"]
    out.append(f'<path d="M{_fmt(vx - 6)} {_fmt(vy - 6)} L{_fmt(vx + 6)} {_fmt(vy)} L{_fmt(vx - 6)} {_fmt(vy + 6)} Z" fill="{vcol}" '
               f'{"filter=\"url(#gl)\"" if valve_bad else ""}/>')
    # pump: base box + motor cylinder lying along x
    out.append(iso.box(2.25, 5.85, 0, 0.85, 0.7, 0.62, eq_top, eq_l, eq_r, stroke))
    cx, cy = iso.p(2.7, 6.55, 0.33)
    out.append(f'<circle cx="{_fmt(cx)}" cy="{_fmt(cy)}" r="5.2" fill="none" stroke="{water}" stroke-width="1.6"/>'
               f'<path d="M{_fmt(cx)} {_fmt(cy - 4)} L{_fmt(cx + 1.2)} {_fmt(cy)} L{_fmt(cx)} {_fmt(cy + 4)} L{_fmt(cx - 1.2)} {_fmt(cy)}Z" '
               f'fill="{water}" class="spin"/>')
    # pressure tank
    out.append(iso.cylinder(3.95, 6.2, 0, 0.36, 1.55, "tankbad" if tank_bad else "tank", eq_top, stroke,
                            'filter="url(#gl)"' if tank_bad else ""))

    # diagnosis highlights
    if leak:
        kf = max(0, floors - 2)
        lx, lz = bx0 + 2.6, 0.3 + kf * fh - 0.08
        out.append(iso.ring(lx, ry_, lz, 0.35, bad))
        px, py = iso.p(lx, ry_, lz)
        out.append(f'<circle cx="{_fmt(px)}" cy="{_fmt(py)}" r="3.4" fill="{bad}" filter="url(#gl)"/>')
        gx, gy = iso.p(lx, ry_ + 0.45, 0)
        fall = py - gy
        out.append(f'<path class="drip" d="M{_fmt(px)} {_fmt(py + 3)} q3 5 0 8 q-3 -3 0 -8z" fill="{bad}" '
                   f'style="--fall:{_fmt(-fall - 8)}px"/>')
        out.append(f'<ellipse cx="{_fmt(gx)}" cy="{_fmt(gy)}" rx="{_fmt(1.1 * S)}" ry="{_fmt(0.45 * S)}" fill="{bad}" opacity=".22"/>')
        out.append(iso.ring(lx, ry_ + 0.45, 0, 0.6, bad, "pulse slow"))
        lx0, ly0 = 150, 30
        out.append(f'<path d="M{_fmt(px - 3)} {_fmt(py - 3)} L{_fmt(lx0 + 60)} {_fmt(ly0 + 8)}" '
                   f'fill="none" stroke="{bad}" stroke-width="1" stroke-dasharray="2 3" opacity=".85"/>')
        out.append(_label(lx0, ly0, leak_text, p["ink"], p["surface"], bad, anchor="start", size=11, weight=700, color=bad))
    if valve_bad:
        out.append(iso.ring(1.5, 6.2, pz, 0.32, bad))
    if tank_bad:
        out.append(iso.ring(3.95, 6.2, 0.8, 0.55, bad))

    # labels
    def lab(x, y, z, text, dy=0, **kw):
        a, b = iso.p(x, y, z)
        return _label(a, b + dy, text, p["ink"], p["surface"], p["line"], **kw)

    out.append(lab(0.0, 6.2, 1.5, "depo", dy=-12, color=p["muted"]))
    out.append(lab(1.5, 6.2, pz, "çek valf", dy=20, size=9.5, color=bad if valve_bad else p["muted"]))
    out.append(lab(2.7, 6.55, 0, "pompa", dy=20, color=p["muted"]))
    out.append(lab(3.95, 6.2, 1.55, f"basınç tankı {tank_l:.0f} L", dy=-14, size=9.5, color=bad if tank_bad else p["muted"]))
    out.append(lab(bx0 + bdx / 2, by0 + bdy / 2, H + 0.18, f"{n_apartments} daire", dy=-2, weight=700))
    # night callout
    out.append(f'<text x="12" y="20" font-size="11" fill="{p["muted"]}">dün gece 02–05</text>'
               f'<text x="12" y="44" font-size="24" font-weight="800" fill="{bad if alarm else p["ink"]}">{night_starts}'
               f'<tspan font-size="11" font-weight="500" fill="{p["muted"]}"> pompa kalkışı</tspan></text>')

    defs = f"""<defs>
<filter id="gl" x="-60%" y="-60%" width="220%" height="220%"><feGaussianBlur stdDeviation="2.4" result="b"/>
<feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
<radialGradient id="shadow"><stop offset="0" stop-color="#000" stop-opacity="{.35 if dark else .12}"/>
<stop offset="1" stop-color="#000" stop-opacity="0"/></radialGradient>
<linearGradient id="water" x1="0" x2="1"><stop offset="0" stop-color="{water}" stop-opacity=".75"/>
<stop offset=".55" stop-color="{water}" stop-opacity=".45"/><stop offset="1" stop-color="{water}" stop-opacity=".25"/></linearGradient>
<linearGradient id="glass" x1="0" x2="1"><stop offset="0" stop-color="#FFFFFF" stop-opacity=".35"/>
<stop offset="1" stop-color="{water}" stop-opacity=".35"/></linearGradient>
<linearGradient id="tank" x1="0" x2="1"><stop offset="0" stop-color="{p['teal']}"/><stop offset="1" stop-color="{p['teal']}" stop-opacity=".45"/></linearGradient>
<linearGradient id="tankbad" x1="0" x2="1"><stop offset="0" stop-color="{bad}"/><stop offset="1" stop-color="{bad}" stop-opacity=".45"/></linearGradient>
</defs>
<style>
@keyframes fl {{ to {{ stroke-dashoffset: -28; }} }}
@keyframes pu {{ 0% {{ transform: scale(.5); opacity: .95 }} 100% {{ transform: scale(1.9); opacity: 0 }} }}
@keyframes dr {{ 0% {{ transform: translateY(0); opacity: 1 }} 85% {{ opacity: 1 }} 100% {{ transform: translateY(var(--fall)); opacity: 0 }} }}
@keyframes sp {{ to {{ transform: rotate(360deg) }} }}
.flow {{ stroke-dasharray: 3 11; animation: fl 1.1s linear infinite; }}
.pulse {{ transform-box: fill-box; transform-origin: center; animation: pu 1.7s ease-out infinite; }}
.pulse.slow {{ animation-duration: 2.6s; }}
.drip {{ animation: dr 1.3s ease-in infinite; }}
.spin {{ transform-box: fill-box; transform-origin: center; animation: sp 1.4s linear infinite; }}
</style>"""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_fmt(W)} {_fmt(Hh)}" '
            f'font-family="Inter, Helvetica, Arial, sans-serif">{defs}{"".join(out)}</svg>')


def twin_img(svg: str, max_w: int = 440) -> str:
    b64 = base64.b64encode(svg.encode("utf-8")).decode()
    return (f'<img src="data:image/svg+xml;base64,{b64}" style="width:100%;max-width:{max_w}px;margin:0 auto;display:block" '
            f'alt="tesisat şeması">')
