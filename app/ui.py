"""Presentation design system for the 3-screen Aegis panel: theme palette, CSS, HTML components, charts.

Data helpers stay in common.py; this module only draws. Works in both Streamlit theme bases (dark is the default).
"""

from __future__ import annotations

import base64

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import common as cm
from common import C, build_alert, fmt_num

DARK = dict(bg="#08131F", surface="#0F1E2E", surface2="#14283C", line="rgba(140,175,210,.16)", ink="#E9F1F8",
            muted="#8EA4BA", accent="#3CC4FF", accent_soft="rgba(60,196,255,.16)", teal="#2DD4BF",
            red="#FF5D62", red_soft="rgba(255,93,98,.14)", amber="#F6B94A", green="#34D399", gray="#5F7489",
            bar="#2F6F9A", grid="rgba(140,175,210,.10)", glow="0 0 0 1px rgba(140,175,210,.10), 0 18px 40px rgba(0,0,0,.35)")
LIGHT = dict(bg="#F2F6FA", surface="#FFFFFF", surface2="#F6F9FC", line="#DDE6EF", ink="#0E2236", muted="#5A6E84",
             accent="#0A7BD3", accent_soft="rgba(10,123,211,.10)", teal="#0E9C89", red="#DF464C",
             red_soft="rgba(223,70,76,.08)", amber="#D8921A", green="#1E9E6A", gray="#8A97A6", bar="#8FC3E8",
             grid="#E8EEF4", glow="0 1px 2px rgba(14,34,54,.05), 0 10px 30px rgba(14,34,54,.07)")


def pal() -> dict:
    try:
        return LIGHT if st.get_option("theme.base") == "light" else DARK
    except Exception:
        return DARK


def sev_color(sev: str) -> str:
    p = pal()
    return {"alarm": p["red"], "watch": p["amber"], "ok": p["green"], "shadow": p["gray"]}[sev]


SHORT_TR = {"leak": "Kaçak", "check_valve": "Çek valf", "tank_fault": "Tank arızası", "normal": "Olağandışı"}
SEV_TR = {"alarm": "Uyarı", "watch": "İzleniyor", "ok": "Normal", "shadow": "Öğreniyor"}


def css() -> str:
    p = pal()
    return f"""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
.stApp {{ font-family: Inter, -apple-system, "Segoe UI", sans-serif; }}
.stApp {{ background: radial-gradient(1200px 500px at 70% -10%, {p['accent_soft']}, transparent 60%), {p['bg']}; }}
.block-container {{ padding: 3.4rem 1.6rem .6rem 1.6rem !important; max-width: 1880px; }}
header[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stVerticalBlock"] {{ gap: .7rem; }}
.ae-card {{ background:{p['surface']}; border:1px solid {p['line']}; border-radius:16px; padding:14px 16px;
  box-shadow:{p['glow']}; }}
.ae-h {{ color:{p['muted']}; font-size:.8rem; font-weight:600; margin:0 0 8px 0; display:flex;
  justify-content:space-between; align-items:center; }}
.ae-h b {{ color:{p['ink']}; font-weight:600; }}
.ae-top {{ display:flex; align-items:flex-end; justify-content:space-between; gap:24px; margin-bottom:2px; }}
.ae-title {{ font-size:1.55rem; font-weight:800; color:{p['ink']}; letter-spacing:-.02em; line-height:1.1; }}
.ae-title span {{ color:{p['accent']}; }}
.ae-sub {{ color:{p['muted']}; font-size:.85rem; margin-top:4px; }}
.ae-kpis {{ display:flex; gap:10px; }}
.ae-kpi {{ background:{p['surface']}; border:1px solid {p['line']}; border-radius:14px; padding:8px 14px; min-width:150px; }}
.ae-kpi .v {{ font-size:1.35rem; font-weight:700; color:{p['ink']}; font-variant-numeric:tabular-nums; line-height:1.2; }}
.ae-kpi .l {{ font-size:.72rem; color:{p['muted']}; }}
.ae-kpi .v small {{ font-size:.78rem; font-weight:500; color:{p['muted']}; }}
.ae-fleet a {{ display:flex; align-items:center; gap:10px; padding:6px 10px; border-radius:11px; text-decoration:none;
  color:{p['ink']}; border:1px solid transparent; }}
.ae-fleet a:hover {{ background:{p['surface2']}; }}
.ae-fleet a.sel {{ background:{p['surface2']}; border-color:{p['line']}; box-shadow: inset 3px 0 0 {p['accent']}; }}
.ae-fleet a > span:nth-child(2) {{ min-width:0; flex:1; }}
.ae-fleet .n {{ font-weight:600; font-size:.86rem; line-height:1.2; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.ae-fleet .s {{ color:{p['muted']}; font-size:.7rem; white-space:nowrap; }}
.ae-fleet .spark {{ flex:none; opacity:.95; }}
.ae-fleet .r {{ min-width:70px; flex:none; text-align:right; font-size:.74rem; color:{p['muted']}; white-space:nowrap; }}
.ae-fleet .r b {{ display:block; font-size:.8rem; }}
.ae-dot {{ width:10px; height:10px; border-radius:50%; flex:none; background:var(--c);
  box-shadow:0 0 0 4px color-mix(in srgb, var(--c) 20%, transparent), 0 0 12px var(--c); }}
.ae-alert {{ position:relative; overflow:hidden; border-radius:18px; padding:13px 20px; border:1px solid {p['line']};
  background: linear-gradient(110deg, color-mix(in srgb, var(--c) 16%, {p['surface']}) 0%, {p['surface']} 55%);
  box-shadow:{p['glow']}; }}
.ae-alert:before {{ content:""; position:absolute; left:0; top:0; bottom:0; width:5px; background:var(--c);
  box-shadow:0 0 18px var(--c); }}
.ae-chip {{ display:inline-flex; align-items:center; gap:7px; font-size:.74rem; font-weight:700; color:var(--c);
  background:color-mix(in srgb, var(--c) 14%, transparent); padding:3px 10px; border-radius:999px; }}
.ae-alert .t {{ font-size:1.4rem; font-weight:800; color:{p['ink']}; margin:6px 0 2px; letter-spacing:-.015em; }}
.ae-alert .d {{ color:{p['muted']}; font-size:.82rem; line-height:1.4; max-width:880px; }}
.ae-stats {{ display:flex; gap:30px; margin:10px 0 10px; }}
.ae-stats .v {{ font-size:1.7rem; font-weight:800; color:{p['ink']}; font-variant-numeric:tabular-nums; line-height:1.1; }}
.ae-stats .v small {{ font-size:.85rem; font-weight:600; color:{p['muted']}; margin-left:3px; }}
.ae-stats .l {{ font-size:.72rem; color:{p['muted']}; }}
.ae-next {{ display:flex; gap:10px; align-items:flex-start; background:{p['surface2']}; border:1px solid {p['line']};
  border-radius:12px; padding:9px 12px; font-size:.85rem; color:{p['ink']}; }}
.ae-next b {{ color:{p['accent']}; white-space:nowrap; }}
.ae-prob {{ display:grid; grid-template-columns: 118px 1fr 38px; align-items:center; gap:8px; margin:7px 0;
  font-size:.8rem; color:{p['ink']}; }}
.ae-prob .bar {{ height:8px; border-radius:99px; background:{p['surface2']}; overflow:hidden; }}
.ae-prob .bar i {{ display:block; height:100%; border-radius:99px; background:var(--c); box-shadow:0 0 10px var(--c); }}
.ae-prob .pc {{ text-align:right; font-variant-numeric:tabular-nums; color:{p['muted']}; }}
.ae-why {{ margin:10px 0 0 !important; padding:0 !important; list-style:none; font-size:.8rem; color:{p['muted']}; }}
.ae-why li {{ margin:0 !important; padding:5px 0; border-top:1px dashed {p['line']}; }}
.ae-why b {{ color:{p['ink']}; }}
.ae-legend {{ display:flex; gap:14px; font-size:.72rem; color:{p['muted']}; }}
.ae-legend i {{ display:inline-block; width:9px; height:9px; border-radius:3px; margin-right:5px; vertical-align:-1px; }}
.ae-flow {{ display:grid; grid-template-columns: repeat(5, 1fr); gap:0; }}
.ae-step {{ position:relative; padding:12px 16px 12px 16px; }}
.ae-step + .ae-step:before {{ content:""; position:absolute; left:-7px; top:30px; width:14px; height:14px;
  border-top:2px solid {p['accent']}; border-right:2px solid {p['accent']}; transform:rotate(45deg); opacity:.7; }}
.ae-step .k {{ font-size:.7rem; color:{p['accent']}; font-weight:700; }}
.ae-step .t {{ font-size:.98rem; font-weight:700; color:{p['ink']}; margin:2px 0 3px; }}
.ae-step .d {{ font-size:.76rem; color:{p['muted']}; line-height:1.4; }}
.ae-hero {{ display:flex; align-items:center; gap:22px; }}
.ae-hero .big {{ font-size:4.2rem; font-weight:800; line-height:.95; letter-spacing:-.04em;
  background:linear-gradient(120deg, {p['accent']}, {p['teal']}); -webkit-background-clip:text; color:transparent; }}
.ae-hero .txt {{ color:{p['ink']}; font-size:1.05rem; font-weight:600; line-height:1.35; }}
.ae-hero .txt span {{ display:block; color:{p['muted']}; font-size:.8rem; font-weight:400; margin-top:4px; }}
.ae-cmp {{ display:grid; grid-template-columns: 1fr auto auto; gap:6px 18px; align-items:baseline; font-size:.82rem; }}
.ae-cmp .h {{ color:{p['muted']}; font-size:.7rem; }}
.ae-cmp .m {{ color:{p['ink']}; }}
.ae-cmp .a {{ font-weight:800; color:{p['accent']}; font-size:1.15rem; text-align:right; font-variant-numeric:tabular-nums; }}
.ae-cmp .b {{ font-weight:600; color:{p['muted']}; font-size:1rem; text-align:right; font-variant-numeric:tabular-nums; }}
.ae-note {{ color:{p['muted']}; font-size:.74rem; }}
.ae-badge {{ font-size:.7rem; font-weight:600; color:{p['amber']}; border:1px solid {p['amber']}; border-radius:99px;
  padding:1px 8px; margin-left:8px; vertical-align:middle; }}
div[class*="st-key-card"] {{ background:{p['surface']}; border:1px solid {p['line']}; border-radius:16px;
  padding:12px 14px 6px 14px; box-shadow:{p['glow']}; gap:.35rem; }}
.st-key-controls {{ background:{p['surface']}; border:1px solid {p['line']}; border-radius:16px; padding:10px 16px 4px;
  box-shadow:{p['glow']}; }}
@keyframes ae-flow {{ to {{ stroke-dashoffset: -24; }} }}
@keyframes ae-pulse {{ 0% {{ r: 7; opacity:.9 }} 100% {{ r: 22; opacity:0 }} }}
@keyframes ae-drip {{ 0% {{ transform: translateY(0); opacity:1 }} 80% {{ opacity:1 }} 100% {{ transform: translateY(16px); opacity:0 }} }}
.ae-pipe {{ stroke-dasharray: 6 6; animation: ae-flow 1.2s linear infinite; }}
.ae-pulse {{ animation: ae-pulse 1.6s ease-out infinite; }}
.ae-drip {{ animation: ae-drip 1.4s ease-in infinite; transform-box: fill-box; }}
</style>"""


def setup() -> None:
    try:
        st.set_page_config(page_title="Aegis", page_icon=":material/water_drop:", layout="wide",
                           initial_sidebar_state="collapsed")
    except Exception:
        pass
    st.html(css())


def topbar(title_html: str, sub: str, right_html: str = "") -> None:
    st.html(f'<div class="ae-top"><div><div class="ae-title">{title_html}</div><div class="ae-sub">{sub}</div></div>'
            f'{right_html}</div>')


def kpis(items: list[tuple[str, str]]) -> str:
    return '<div class="ae-kpis">' + "".join(f'<div class="ae-kpi"><div class="v">{v}</div><div class="l">{l}</div></div>'
                                             for v, l in items) + "</div>"


# ---------------------------------------------------------------- components
def fleet_html(fleet: pd.DataFrame, buildings: dict, selected: str, history: dict | None = None) -> str:
    rows = []
    for _, f in fleet.iterrows():
        r, sev = f.row, f.severity
        if sev == "alarm":
            right = f'<b style="color:{sev_color(sev)}">{SHORT_TR.get(r.diagnosis, r.diagnosis)}</b>'
            right += f"{fmt_num(r.leak_lph_est)} L/saat" if r.diagnosis == "leak" else f"{int(r.get('alarm_streak', 1))} gecedir"
        elif sev == "watch":
            right = f'<b style="color:{sev_color(sev)}">İzleniyor</b>{int(r.night_starts)} kalkış'
        elif sev == "shadow":
            right = "<b>Öğreniyor</b>gölge mod"
        else:
            right = f'<b style="color:{sev_color(sev)}">Normal</b>{int(r.night_starts)} kalkış'
        cls = "sel" if f.building_id == selected else ""
        cfg = buildings[f.building_id]
        rows.append(f'<a class="{cls}" href="?b={f.building_id}" target="_self"><span class="ae-dot" '
                    f'style="--c:{sev_color(sev)}"></span><span><div class="n">{f["name"]}</div>'
                    f'<div class="s">{f.district} · {cfg.n_apartments} daire</div></span>'
                    f'{sparkline(history[f.building_id], sev_color(sev)) if history else ""}<span class="r">{right}</span></a>')
    return '<div class="ae-fleet">' + "".join(rows) + "</div>"


def alert_hero(row: pd.Series, cfg, alert: dict, compact: bool = False) -> str:
    p = pal()
    sev = alert["severity"]
    c = sev_color(sev)
    streak = int(row.get("alarm_streak", row.nights_persisting))
    chip = SEV_TR[sev] + (f" · {streak}. gece" if sev == "alarm" and streak > 0 else "")
    if sev == "alarm" and row.diagnosis == "leak":
        mid = (row.cost_tl_month_low + row.cost_tl_month_high) / 2
        stats = [(f"~{fmt_num(row.leak_lph_est)}<small>L/saat</small>", "tahmini kaçak"),
                 (f"{fmt_num(row.water_m3_month, 1)}<small>m³/ay</small>", "boşa giden su"),
                 (f"~{fmt_num(round(mid / 50) * 50)}<small>₺/ay</small>", "fatura etkisi"),
                 (f"%{round(row.confidence * 100)}", "teşhis güveni")]
    else:
        band = "–" if pd.isna(row.normal_high) else f"{fmt_num(row.normal_low)}–{fmt_num(row.normal_high)}"
        stats = [(f"{int(row.night_starts)}<small>kez</small>", "dün gece pompa"),
                 (band, "bu binanın normali"),
                 (SHORT_TR.get(row.diagnosis, "Normal") if row.diagnosis != "normal" else "Normal", "olası neden"),
                 (f"%{round(row.confidence * 100)}", "model güveni")]
    st_html = "".join(f'<div><div class="v">{v}</div><div class="l">{l}</div></div>' for v, l in stats)
    title = f'{cfg.name}: {alert["title"].lower()}' if sev == "alarm" else f'{cfg.name}: {alert["title"].lower()}'
    return (f'<div class="ae-alert" style="--c:{c}"><span class="ae-chip"><span class="ae-dot" style="--c:{c}"></span>'
            f'{chip}</span><div class="t">{title}</div>'
            + ("" if compact else f'<div class="d">{alert["diagnosis_text"]}</div>')
            + f'<div class="ae-stats">{st_html}</div>'
            f'<div class="ae-next"><b>Sonraki adım</b><span>{alert["next_step"]}</span></div></div>')


def prob_bars(row: pd.Series) -> str:
    p = pal()
    probs = {k: float(row[f"p_{k}"]) for k in C.LABELS}
    top = max(probs, key=probs.get)
    out = []
    for k in sorted(C.LABELS, key=lambda k: -probs[k]):
        c = sev_color("alarm") if (k == top and k != "normal") else (p["green"] if k == top else p["gray"])
        out.append(f'<div class="ae-prob" style="--c:{c}"><span>{C.LABEL_TR[k]}</span><div class="bar">'
                   f'<i style="width:{probs[k] * 100:.1f}%"></i></div><span class="pc">%{probs[k] * 100:.0f}</span></div>')
    return "".join(out)


def why_list(row: pd.Series, cfg) -> str:
    band = "" if pd.isna(row.normal_high) else f" (normali {fmt_num(row.normal_low)}–{fmt_num(row.normal_high)})"
    items = [f"Dün gece pompa <b>{int(row.night_starts)} kez</b> kalktı{band}",
             (f"Uyarı <b>{int(row.get('alarm_streak', 0))} gecedir</b> sürüyor" if row.alarm else
              f"Olağandışı desen <b>{int(row.nights_persisting)} gecedir</b> görülüyor" if row.nights_persisting > 0
              else "Son gecelerde olağandışı desen <b>yok</b>"),
             "Veri: <b>basınç + çalış/dur</b> (Seviye 2)" if cfg.has_pressure else "Veri: <b>yalnız çalış/dur</b> (Seviye 1)"]
    return '<ul class="ae-why">' + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


def schematic(cfg, row: pd.Series | None, alert: dict | None, width: str = "100%", max_w: int = 440) -> str:
    """Isometric digital twin (see twin.py); highlights the diagnosed part when there is an alarm."""
    import twin
    p = pal()
    alarm = bool(alert and alert["severity"] == "alarm")
    diag = row.diagnosis if row is not None else "normal"
    lph = float(row.leak_lph_est) if row is not None else 0.0
    svg = twin.twin_svg(p, p is DARK, cfg.n_apartments, cfg.tank_volume_l, diag, alarm,
                        int(row.night_starts) if row is not None else 0, lph, f"gizli kaçak ~{fmt_num(lph)} L/saat")
    return twin.twin_img(svg, max_w)


def sparkline(values, color: str, w: int = 50, h: int = 20) -> str:
    """Tiny line of the last nights' pump starts, as a data-URI image."""
    v = [float(x) for x in values]
    if not v:
        return ""
    hi = max(max(v), 3.0)
    n = len(v)
    pts = [(2 + i * (w - 6) / max(n - 1, 1), h - 3 - (x / hi) * (h - 7)) for i, x in enumerate(v)]
    d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    area = f"2,{h - 2} " + d + f" {pts[-1][0]:.1f},{h - 2}"
    lx, ly = pts[-1]
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">'
           f'<polygon points="{area}" fill="{color}" opacity=".16"/>'
           f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="1.6" stroke-linejoin="round"/>'
           f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="2.3" fill="{color}"/></svg>')
    b64 = base64.b64encode(svg.encode()).decode()
    return f'<img class="spark" src="data:image/svg+xml;base64,{b64}" width="{w}" height="{h}" alt="">'


DISTRICT_LL = {  # lat, lon (approximate district centres)
    "Kadıköy": (40.99, 29.03), "Beşiktaş": (41.04, 29.00), "Ataşehir": (40.98, 29.12), "Maltepe": (40.93, 29.13),
    "Kartal": (40.89, 29.19), "Nilüfer": (40.21, 28.98), "Çankaya": (39.92, 32.85), "Konak": (38.42, 27.13),
    "Karşıyaka": (38.46, 27.11), "Bornova": (38.47, 27.22), "Mezitli": (36.75, 34.53), "İstanbul": (41.01, 28.98),
}
CITY_OF = {"Kadıköy": "İstanbul", "Beşiktaş": "İstanbul", "Ataşehir": "İstanbul", "Maltepe": "İstanbul",
           "Kartal": "İstanbul", "Nilüfer": "Bursa", "Çankaya": "Ankara", "Konak": "İzmir", "Karşıyaka": "İzmir",
           "Bornova": "İzmir", "Mezitli": "Mersin"}


def turkey_map(fleet: pd.DataFrame, buildings: dict, selected: str, height: int = 170) -> go.Figure:
    """Buildings as glowing dots on a Turkey map (plotly geo, coloured by status)."""
    p = pal()
    rows = []
    for _, f in fleet.iterrows():
        ll = DISTRICT_LL.get(f.district)
        if ll is None:
            continue
        # small deterministic offset so buildings in one city do not sit on top of each other
        k = sum(ord(ch) for ch in f.building_id)
        rows.append(dict(lat=ll[0] + ((k % 5) - 2) * 0.06, lon=ll[1] + ((k % 3) - 1) * 0.09, sev=f.severity,
                         name=f["name"], sel=f.building_id == selected))
    df = pd.DataFrame(rows)
    fig = go.Figure()
    if not df.empty:
        order = {"ok": 0, "shadow": 0, "watch": 1, "alarm": 2}
        df = df.sort_values("sev", key=lambda s: s.map(order))
        cols = [sev_color(s) for s in df.sev]
        fig.add_trace(go.Scattergeo(lat=df.lat, lon=df.lon, mode="markers", hoverinfo="skip",
                                    marker=dict(size=[26 if s == "alarm" else 16 for s in df.sev], color=cols, opacity=.22,
                                                line=dict(width=0))))
        fig.add_trace(go.Scattergeo(lat=df.lat, lon=df.lon, mode="markers", text=df.name,
                                    hovertemplate="%{text}<extra></extra>",
                                    marker=dict(size=[11 if sel else 8 for sel in df.sel], color=cols,
                                                line=dict(width=[2 if sel else 0 for sel in df.sel], color=p["ink"]))))
        cities = {}
        for d in fleet.district:
            c = CITY_OF.get(d)
            if c and d in DISTRICT_LL:
                cities.setdefault(c, DISTRICT_LL[d])
        pos = {"İstanbul": "top center", "Bursa": "bottom left", "İzmir": "middle left", "Ankara": "top center",
               "Mersin": "bottom center"}
        fig.add_trace(go.Scattergeo(lat=[v[0] for v in cities.values()], lon=[v[1] for v in cities.values()],
                                    mode="text", text=[f" {c} " for c in cities], hoverinfo="skip",
                                    textposition=[pos.get(c, "top center") for c in cities],
                                    textfont=dict(size=10, color=p["ink"])))
    land = "#1B3652" if p is DARK else "#DCE6F0"
    fig.update_geos(projection_type="mercator", center=dict(lat=39.0, lon=35.0), projection_scale=0.9,
                    lonaxis_range=[25.4, 45.2], lataxis_range=[35.7, 42.3],
                    showland=True, landcolor=land, showcountries=True, countrycolor="#33557A" if p is DARK else "#B5C6D8", countrywidth=.6,
                    showcoastlines=True, coastlinecolor="#4A7AA8" if p is DARK else "#8FA9C2", coastlinewidth=1,
                    showocean=True, oceancolor="#0C1A29" if p is DARK else "#EEF4FA", showlakes=False, showframe=False, resolution=50,
                    bgcolor="rgba(0,0,0,0)")
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)", showlegend=False,
                      hoverlabel=dict(bgcolor=p["surface2"], font_color=p["ink"]))
    return fig


# ---------------------------------------------------------------- charts
def _layout(fig: go.Figure, height: int, **kw) -> go.Figure:
    p = pal()
    fig.update_layout(height=height, margin=dict(l=6, r=8, t=8, b=4), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter, -apple-system, sans-serif",
                                                              color=p["muted"], size=11.5),
                      showlegend=False, hoverlabel=dict(bgcolor=p["surface2"], font_color=p["ink"]), **kw)
    fig.update_xaxes(showgrid=False, linecolor=p["line"], zeroline=False)
    fig.update_yaxes(gridcolor=p["grid"], zeroline=False)
    return fig


def nights_chart(d: pd.DataFrame, height: int = 230, show_rule: bool = False, x_range=None) -> go.Figure:
    p = pal()
    x = pd.to_datetime(d["date"])
    colors = np.where(d["alarm"], p["red"], np.where(d["is_anomalous_night"], p["amber"], p["bar"]))
    fig = go.Figure()
    if d["normal_high"].notna().any():
        fig.add_trace(go.Scatter(x=x, y=d["normal_high"] + 0.5, mode="lines", line=dict(width=1, shape="hv", color=p["teal"], dash="dot"),
                                 hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=(d["normal_low"] - 0.5).clip(lower=0), mode="lines",
                                 line=dict(width=0, shape="hv"), fill="tonexty",
                                 fillcolor="rgba(45,212,191,.10)", hoverinfo="skip"))
    fig.add_trace(go.Bar(x=x, y=d["night_starts"], marker=dict(color=colors, cornerradius=4),
                         customdata=np.where(d["alarm"], "uyarı", np.where(d["is_anomalous_night"],
                                             "olağandışı desen (süre/aralık/basınç)", "normal gece")),
                         hovertemplate="%{x|%d.%m} · <b>%{y} kalkış</b><br>%{customdata}<extra></extra>"))
    if show_rule:
        r = d[d["rule_alarm"]]
        fig.add_trace(go.Scatter(x=pd.to_datetime(r["date"]), y=r["night_starts"] + 0.7, mode="markers",
                                 marker=dict(symbol="triangle-down", size=9, color=p["muted"]),
                                 hovertemplate="sabit kural alarmı<extra></extra>"))
    _layout(fig, height, bargap=0.28)
    fig.update_yaxes(rangemode="tozero", dtick=2)
    ticks = x[::7] if len(x) else x
    fig.update_xaxes(range=x_range, tickvals=list(ticks), ticktext=[f"{t.day} {cm.TR_MONTHS[t.month - 1]}" for t in ticks])
    return fig


def pressure_chart(cfg, pressure, on_s, off_s, height: int = 200) -> go.Figure:
    p = pal()
    t0, t1 = C.NIGHT_START_H * 3600, C.NIGHT_END_H * 3600
    fig = go.Figure()
    for a, b in zip(on_s, off_s):
        if t0 <= a < t1:
            fig.add_vrect(x0=a / 3600, x1=max(b, a + 60) / 3600, fillcolor=p["amber"], opacity=0.28, line_width=0)
    if pressure is not None:
        x = np.arange(len(pressure)) / 3600 + C.NIGHT_START_H
        fig.add_trace(go.Scatter(x=x[::4], y=pressure[::4], mode="lines", line=dict(color=p["accent"], width=1.8),
                                 fill="tozeroy", fillcolor=p["accent_soft"], hovertemplate="%{y:.2f} bar<extra></extra>"))
        for y in (cfg.cut_in_bar, cfg.cut_out_bar):
            fig.add_hline(y=y, line_dash="dot", line_color=p["gray"], line_width=1)
        fig.update_yaxes(range=[cfg.cut_in_bar - 0.35, cfg.cut_out_bar + 0.35],
                         tickvals=[cfg.cut_in_bar, cfg.cut_out_bar],
                         ticktext=[f"{fmt_num(cfg.cut_in_bar, 1)} bar · kalkar", f"{fmt_num(cfg.cut_out_bar, 1)} bar · durur"])
    else:
        fig.update_yaxes(visible=False, range=[0, 1])
    _layout(fig, height)
    ticks = [2 + i * 0.5 for i in range(7)]
    fig.update_xaxes(range=[2, 5], tickvals=ticks, ticktext=[f"{int(h):02d}:{int((h % 1) * 60):02d}" for h in ticks])
    return fig


def card_head(left: str, right: str = "") -> str:
    return f'<div class="ae-h"><span>{left}</span><span>{right}</span></div>'


def legend(items: list[tuple[str, str]]) -> str:
    return '<div class="ae-legend">' + "".join(f'<span><i style="background:{c}"></i>{t}</span>' for c, t in items) + "</div>"


def gain_card(d: pd.DataFrame, cfg) -> str:
    """Saved water (if a leak is caught) + false-alarm nights vs the fixed rule after the learning period."""
    p = pal()
    last = d.iloc[-1]
    m3, lo, hi = cm.saved_water(last, cfg)
    g = d[~d.in_shadow]
    fa_rule = int((g.rule_alarm & (g.true_label == "normal")).sum())
    fa_ours = int((g.alarm & (g.true_label == "normal")).sum())
    if m3 > 0:
        left = (f'<div class="v">{fmt_num(m3, 1)}<small>m³</small></div><div class="l">kurtarılan su ≈ '
                f'{cm.cost_range_text(lo, hi)}<br>sistemsiz ~{C.TYPICAL_DETECTION_DAYS_WITHOUT_SYSTEM} günde fark edilirdi</div>')
    else:
        msg = ("su kaybı yok; bu arıza<br>enerji ve pompa ömrü yer" if bool(last.alarm) and last.diagnosis != "normal"
               else "aktif kaçak yok;<br>yakalanınca sayaç başlar")
        left = f'<div class="v">–</div><div class="l">{msg}</div>'
    right = (f'<div class="v"><span style="color:{p["muted"]}">{fa_rule}</span>'
             f'<small style="margin:0 8px">→</small><span style="color:{p["accent"]}">{fa_ours}</span></div>'
             f'<div class="l">yanlış alarm gecesi ({len(g)} gecede)<br>sabit kural → Aegis</div>')
    return f'<div class="ae-stats" style="margin:4px 0 2px;justify-content:space-between"><div>{left}</div><div>{right}</div></div>'


PRESSURE_HINT = {"leak": "kaçakta basınç düzenli iner, pompa saat gibi kalkar",
                 "check_valve": "pompa durur durmaz basınç sert düşer: su depoya geri kaçıyor",
                 "tank_fault": "tank arızası en çok gündüz görülür; gece normale yakın"}


def pressure_hint(row: pd.Series) -> str:
    key = row.diagnosis if bool(row.alarm) else "normal"
    return PRESSURE_HINT.get(key, "sessiz gecede basınç yavaş iner, pompa nadiren kalkar")
