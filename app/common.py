"""Shared helpers for the Aegis panel: data loading, styling, charts, small calculations."""

from __future__ import annotations

import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "app")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from aegis import config as C  # noqa: E402
from aegis.explain import build_alert, cost_range_text, fmt_num  # noqa: E402
from aegis.types import BuildingConfig  # noqa: E402

PAL = dict(ink="#12263F", muted="#5B6B7F", blue="#1F6FB2", sky="#9CC9EA", mist="#E4EFF9", green="#2E9E6B",
           amber="#E0A21B", red="#D64545", gray="#8A97A6", line="#DCE5EE")
SEV = {"ok": ("Normal", PAL["green"]), "watch": ("İzleniyor", PAL["amber"]),
       "alarm": ("Uyarı", PAL["red"]), "shadow": ("Gölge mod", PAL["gray"])}
SEV_ORDER = {"alarm": 0, "watch": 1, "ok": 2, "shadow": 3}
MONTHS = ["Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"]
PAGES = {
    "list": "pages/1_bina_listesi.py", "summary": "pages/2_bina_ozeti.py", "rhythm": "pages/3_gece_ritmi.py",
    "diag": "pages/4_teshis_detayi.py", "live": "pages/5_canli_senaryo.py", "metrics": "pages/6_model_basarisi.py",
}

CSS = f"""
<style>
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1280px; }}
h1, h2, h3 {{ color: {PAL['ink']}; letter-spacing: -0.01em; }}
[data-testid="stSidebar"] {{ background: #FFFFFF; border-right: 1px solid {PAL['line']}; }}
.brand {{ font-size: 1.5rem; font-weight: 700; color: {PAL['ink']}; letter-spacing: .02em; }}
.brand span {{ color: {PAL['blue']}; }}
.brand-sub {{ color: {PAL['muted']}; font-size: .82rem; margin-top: -.2rem; margin-bottom: .6rem; }}
.page-title {{ font-size: 1.9rem; font-weight: 700; color: {PAL['ink']}; margin: 0; }}
.page-sub {{ color: {PAL['muted']}; margin: .1rem 0 1.2rem 0; }}
.badge-mock {{ display:inline-block; font-size:.7rem; font-weight:600; color:#8A5A00; background:#FFF1CC;
  border:1px solid #F0D68A; border-radius:999px; padding:.1rem .55rem; margin-left:.6rem; vertical-align:middle; }}
.kpi {{ background:#fff; border:1px solid {PAL['line']}; border-radius:14px; padding:1rem 1.2rem; height:100%; }}
.kpi-label {{ color:{PAL['muted']}; font-size:.82rem; }}
.kpi-value {{ color:{PAL['ink']}; font-size:2.1rem; font-weight:700; line-height:1.15; }}
.kpi-sub {{ color:{PAL['muted']}; font-size:.78rem; }}
.card {{ background:#fff; border:1px solid {PAL['line']}; border-radius:14px; padding:1.1rem 1.3rem; }}
.alert {{ background:#fff; border:1px solid {PAL['line']}; border-left:8px solid var(--c); border-radius:14px;
  padding:1.2rem 1.5rem; }}
.alert-tag {{ color:var(--c); font-weight:700; font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; }}
.alert-title {{ font-size:1.5rem; font-weight:700; color:{PAL['ink']}; margin:.15rem 0 .35rem 0; }}
.alert-sum {{ font-size:1.05rem; color:{PAL['ink']}; margin-bottom:.6rem; }}
.alert-diag {{ color:{PAL['muted']}; margin-bottom:.7rem; }}
.alert-next {{ background:{PAL['mist']}; border-radius:10px; padding:.65rem .9rem; color:{PAL['ink']}; }}
.light {{ display:inline-block; width:.9rem; height:.9rem; border-radius:50%; background:var(--c);
  box-shadow:0 0 0 4px color-mix(in srgb, var(--c) 22%, transparent); margin-right:.55rem; vertical-align:middle; }}
.fleet {{ width:100%; border-collapse:separate; border-spacing:0; background:#fff; border:1px solid {PAL['line']};
  border-radius:14px; overflow:hidden; }}
.fleet th {{ text-align:left; font-size:.76rem; color:{PAL['muted']}; font-weight:600; padding:.7rem 1rem;
  border-bottom:1px solid {PAL['line']}; background:#FAFCFE; }}
.fleet td {{ padding:.75rem 1rem; border-bottom:1px solid #EEF3F8; color:{PAL['ink']}; }}
.fleet tr:last-child td {{ border-bottom:none; }}
.fleet .sub {{ color:{PAL['muted']}; font-size:.78rem; }}
.fleet .num {{ text-align:right; font-variant-numeric: tabular-nums; }}
.const {{ display:grid; grid-template-columns: 1fr 1fr; gap:.7rem 1.4rem; }}
.const div span {{ display:block; color:{PAL['muted']}; font-size:.76rem; }}
.const div b {{ color:{PAL['ink']}; font-size:1.05rem; }}
.valve {{ background:#FFF8E6; border:1px solid #F0D68A; border-radius:14px; padding:1rem 1.3rem; }}
.small-note {{ color:{PAL['muted']}; font-size:.8rem; }}
.cmp {{ background:#fff; border:1px solid {PAL['line']}; border-radius:14px; padding:1rem 1.2rem; }}
.cmp-title {{ color:{PAL['muted']}; font-size:.85rem; margin-bottom:.5rem; }}
.cmp-row {{ display:flex; justify-content:space-between; align-items:baseline; }}
.cmp-big {{ font-size:2rem; font-weight:700; }}
.cmp-lab {{ font-size:.75rem; color:{PAL['muted']}; }}
</style>
"""


# ---------------------------------------------------------------- page chrome
def setup(title_in_sidebar: bool = True) -> None:
    try:
        st.set_page_config(page_title="Aegis", page_icon=":material/water_drop:", layout="wide",
                           initial_sidebar_state="expanded")
    except Exception:
        pass
    st.markdown(CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown('<div class="brand">Ae<span>gis</span></div><div class="brand-sub">Hidrofor gece analizi</div>',
                    unsafe_allow_html=True)
        st.toggle("Gerçek etiketi göster (simülasyon)", key="show_truth",
                  help="Yalnız simülasyonda bilinen gerçek arıza etiketini ve kaçak debisini gösterir.")
        data = load_bundle()
        if data["is_mock"]:
            st.markdown('<span class="badge-mock">örnek veri</span>', unsafe_allow_html=True)
            st.caption("Gerçek model çıktısı henüz yüklenmedi; ekrandaki sayılar örnektir.")


def header(title: str, sub: str = "", mock: bool = False) -> None:
    badge = '<span class="badge-mock">örnek veri</span>' if mock else ""
    st.markdown(f'<div class="page-title">{title}{badge}</div><div class="page-sub">{sub}</div>',
                unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "") -> str:
    return f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>' \
           f'<div class="kpi-sub">{sub}&nbsp;</div></div>'


def light(sev: str) -> str:
    name, col = SEV[sev]
    return f'<span class="light" style="--c:{col}"></span><b style="color:{col}">{name}</b>'


def alert_card(alert: dict, extra: str = "") -> None:
    name, col = SEV[alert["severity"]]
    html = (f'<div class="alert" style="--c:{col}"><div class="alert-tag">{name}</div>'
            f'<div class="alert-title">{alert["title"]}</div><div class="alert-sum">{alert["summary"]}</div>'
            f'<div class="alert-diag">{alert["diagnosis_text"]}</div>'
            f'<div class="alert-next"><b>Sonraki adım:</b> {alert["next_step"]}</div>{extra}</div>')
    st.markdown(html, unsafe_allow_html=True)


def fmt_date(s) -> str:
    d = pd.Timestamp(s)
    return f"{d.day} {MONTHS[d.month - 1]}"


# ---------------------------------------------------------------- data
def data_source() -> tuple[Path, bool]:
    real = C.DEMO_DIR
    need = ("buildings.json", "daily.parquet", "pump_events.parquet")
    if not os.environ.get("AEGIS_FORCE_MOCK") and all((real / f).exists() for f in need):
        return real, False
    from mock_data import MOCK_DIR, build_mock
    if not (MOCK_DIR / "daily.parquet").exists():
        build_mock()
    return MOCK_DIR, True


@st.cache_data(show_spinner=False)
def _read_tables(path: str, stamp: float) -> tuple[list[dict], pd.DataFrame, pd.DataFrame]:
    p = Path(path)
    cfgs = json.loads((p / "buildings.json").read_text(encoding="utf-8"))
    daily = pd.read_parquet(p / "daily.parquet")
    events = pd.read_parquet(p / "pump_events.parquet")
    daily = add_derived(daily.sort_values(["building_id", "day_index"]).reset_index(drop=True))
    return cfgs, daily, events


def add_derived(daily: pd.DataFrame) -> pd.DataFrame:
    """Panel-only columns, computed from past days only:
    alarm_streak   consecutive alarm nights up to this day (0 if no alarm)
    detect_delay   nights between the first unusual night of the episode and the first alarm night
    """
    out = []
    for _, g in daily.groupby("building_id", sort=False):
        g = g.sort_values("day_index").copy()
        streak, delay, cur, cur_delay = [], [], 0, 0
        for a, persist in zip(g["alarm"].astype(bool), g["nights_persisting"].astype(int)):
            if a:
                if cur == 0:
                    cur_delay = max(0, persist - 1)
                cur += 1
            else:
                cur, cur_delay = 0, 0
            streak.append(cur)
            delay.append(cur_delay)
        g["alarm_streak"], g["detect_delay"] = streak, delay
        out.append(g)
    return pd.concat(out).reset_index(drop=True) if out else daily


@st.cache_resource(show_spinner=False)
def _open_npz(path: str, stamp: float):
    f = Path(path)
    return np.load(f) if f.exists() else None


def load_bundle() -> dict:
    path, is_mock = data_source()
    stamp = (path / "daily.parquet").stat().st_mtime
    cfgs, daily, events = _read_tables(str(path), stamp)
    fields = BuildingConfig.__dataclass_fields__
    buildings = {c["building_id"]: BuildingConfig(**{k: v for k, v in c.items() if k in fields}) for c in cfgs}
    for i, (bid, b) in enumerate(buildings.items()):
        if not b.name:
            b.name = f"Bina {bid}"
    return dict(path=path, is_mock=is_mock, buildings=buildings, daily=daily, events=events, stamp=stamp)


def get_pressure(bundle: dict, building_id: str, day_index: int):
    npz = _open_npz(str(bundle["path"] / "night_pressure.npz"), bundle["stamp"])
    key = f"{building_id}__{day_index}"
    if npz is None or key not in npz.files:
        return None
    return np.asarray(npz[key], dtype=np.float32)


def load_metrics() -> tuple[dict, bool]:
    real = C.ARTIFACTS_DIR / "metrics.json"
    if real.exists() and not os.environ.get("AEGIS_FORCE_MOCK"):
        try:
            m = json.loads(real.read_text(encoding="utf-8"))
            return m, bool(m.get("mock", False))
        except Exception:
            pass
    from mock_data import MOCK_DIR, build_mock
    if not (MOCK_DIR / "metrics.json").exists():
        build_mock()
    return json.loads((MOCK_DIR / "metrics.json").read_text(encoding="utf-8")), True


def building_days(bundle: dict, building_id: str) -> pd.DataFrame:
    d = bundle["daily"]
    return d[d.building_id == building_id].reset_index(drop=True)


def building_picker(bundle: dict, key: str = "building_id") -> str:
    ids = list(bundle["buildings"])
    cur = st.session_state.get(key, ids[0])
    if cur not in ids:
        cur = ids[0]
    choice = st.selectbox("Bina", ids, index=ids.index(cur), key=f"{key}_picker",
                          format_func=lambda i: f'{bundle["buildings"][i].name} · {bundle["buildings"][i].district}')
    st.session_state[key] = choice
    return choice


# ---------------------------------------------------------------- calculations
def saved_water(last_row: pd.Series, cfg: BuildingConfig) -> tuple[float, float, float]:
    """(m3, TL low, TL high) for an active leak alarm.

    Without the system a hidden leak is noticed ~TYPICAL_DETECTION_DAYS after it starts (bill / damp wall).
    With it, the alert came `detect_delay` nights after the first unusual night, so the water saved is
    leak_lph_est x 24 h x (typical days - detect_delay), assuming the leak is fixed right after the alert.
    """
    if not bool(last_row["alarm"]) or last_row["diagnosis"] != "leak":
        return 0.0, 0.0, 0.0
    delay = int(last_row["detect_delay"]) if "detect_delay" in last_row else int(last_row["nights_persisting"])
    days = max(0, C.TYPICAL_DETECTION_DAYS_WITHOUT_SYSTEM - delay)
    m3 = float(last_row["leak_lph_est"]) * 24 * days / 1000.0
    return m3, m3 * C.WATER_PRICE_TL_M3_LOW, m3 * C.WATER_PRICE_TL_M3_HIGH


def fleet_table(bundle: dict) -> pd.DataFrame:
    rows = []
    for bid, cfg in bundle["buildings"].items():
        d = building_days(bundle, bid)
        if d.empty:
            continue
        r = d.iloc[-1]
        a = build_alert(r, cfg)
        m3, tl_lo, tl_hi = saved_water(r, cfg)
        mid = (r["cost_tl_month_low"] + r["cost_tl_month_high"]) / 2 if a["severity"] == "alarm" else 0.0
        rows.append(dict(building_id=bid, name=cfg.name, district=cfg.district, severity=a["severity"], row=r,
                         alert=a, monthly_tl=mid, saved_m3=m3, saved_lo=tl_lo, saved_hi=tl_hi))
    df = pd.DataFrame(rows)
    df["order"] = df.severity.map(SEV_ORDER)
    return df.sort_values(["order", "monthly_tl"], ascending=[True, False]).reset_index(drop=True)


def save_feedback(building_id: str, day_index: int, feedback: str) -> Path:
    path = Path(os.environ.get("AEGIS_FEEDBACK_PATH", C.DATA_DIR / "feedback.csv"))
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "building_id", "day_index", "feedback"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), building_id, day_index, feedback])
    return path


# ---------------------------------------------------------------- charts
TR_MONTHS = ["Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"]


def base_layout(fig: go.Figure, height: int = 380, **kw) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter, -apple-system, Segoe UI, sans-serif",
                                                color=PAL["ink"], size=13),
        legend=dict(orientation="h", y=1.12, x=0), hoverlabel=dict(bgcolor="white"), **kw)
    fig.update_xaxes(showgrid=False, linecolor=PAL["line"])
    fig.update_yaxes(gridcolor="#EAF0F6", zeroline=False)
    return fig


def night_bar_chart(d: pd.DataFrame, show_rule: bool = False, show_truth: bool = False,
                    height: int = 380, x_range=None) -> go.Figure:
    """Bars: night pump starts. Band: building's learned normal. Colours: blue normal, amber anomalous, red alarm."""
    x = pd.to_datetime(d["date"])
    colors = np.where(d["alarm"], PAL["red"], np.where(d["is_anomalous_night"], PAL["amber"], PAL["sky"]))
    fig = go.Figure()
    if d["normal_high"].notna().any():
        fig.add_trace(go.Scatter(x=x, y=d["normal_high"] + 0.5, mode="lines", line=dict(width=0, shape="hv"),
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=(d["normal_low"] - 0.5).clip(lower=0), mode="lines",
                                 line=dict(width=0, shape="hv"), fill="tonexty", fillcolor="rgba(46,158,107,.16)",
                                 name="Bu binanın normal aralığı", hoverinfo="skip"))
    fig.add_trace(go.Bar(x=x, y=d["night_starts"], marker_color=colors, name="Gece pompa çalışma sayısı",
                         customdata=np.stack([d["normal_low"].fillna(-1), d["normal_high"].fillna(-1),
                                              d["nights_persisting"]], axis=1),
                         hovertemplate="%{x|%d.%m}<br><b>%{y} kez</b> çalıştı<br>%{customdata[2]} gecedir sürüyor"
                                       "<extra></extra>"))
    if show_rule:
        r = d[d["rule_alarm"]]
        fig.add_trace(go.Scatter(x=pd.to_datetime(r["date"]), y=r["night_starts"] + 0.8, mode="markers",
                                 marker=dict(symbol="triangle-down", size=11, color=PAL["ink"]),
                                 name="Sabit kural alarmı (gece > 3)", hovertemplate="Sabit kural alarm verdi<extra></extra>"))
        fig.add_hline(y=C.FIXED_RULE_NIGHT_STARTS, line_dash="dot", line_color=PAL["gray"],
                      annotation_text="sabit eşik: 3", annotation_position="top left")
    if show_truth:
        t = d[d["true_label"] != "normal"]
        fig.add_trace(go.Scatter(x=pd.to_datetime(t["date"]), y=[-0.35] * len(t), mode="markers",
                                 marker=dict(symbol="diamond", size=9, color=PAL["ink"]),
                                 name="Gerçek arıza gecesi (sim.)",
                                 hovertemplate=[f"Gerçek: {C.LABEL_TR.get(l, l)}" for l in t["true_label"]]))
    base_layout(fig, height, bargap=0.25)
    fig.update_yaxes(title="Gece 02–05 pompa çalışma sayısı", rangemode="tozero", dtick=1)
    tick_dates = x[::7] if len(x) else x
    fig.update_xaxes(title="", range=x_range, tickvals=list(tick_dates),
                     ticktext=[f"{t.day} {TR_MONTHS[t.month - 1]}" for t in tick_dates])
    return fig


def pressure_figure(cfg: BuildingConfig, pressure: np.ndarray | None, on_s, off_s, height: int = 340) -> go.Figure:
    t0, t1 = C.NIGHT_START_H * 3600, C.NIGHT_END_H * 3600
    fig = go.Figure()
    ticks = [2 + i * 0.5 for i in range(7)]
    tt = [f"{int(h):02d}:{int((h % 1) * 60):02d}" for h in ticks]
    if pressure is not None:
        x = np.arange(len(pressure)) / 3600 + C.NIGHT_START_H
        step = 5
        fig.add_trace(go.Scatter(x=x[::step], y=pressure[::step], mode="lines", line=dict(color=PAL["blue"], width=1.6),
                                 name="Basınç", hovertemplate="%{y:.2f} bar<extra></extra>"))
        fig.add_hline(y=cfg.cut_in_bar, line_dash="dot", line_color=PAL["gray"], annotation_text="açma basıncı")
        fig.add_hline(y=cfg.cut_out_bar, line_dash="dot", line_color=PAL["gray"], annotation_text="kapama basıncı")
        fig.update_yaxes(title="Basınç (bar)", range=[cfg.cut_in_bar - 0.4, cfg.cut_out_bar + 0.4])
    else:
        fig.update_yaxes(visible=False, range=[0, 1])
    for a, b in zip(on_s, off_s):
        if t0 <= a < t1:
            fig.add_vrect(x0=a / 3600, x1=max(b, a + 90) / 3600, fillcolor=PAL["amber"], opacity=0.35, line_width=0)
    base_layout(fig, height, showlegend=False)
    fig.update_xaxes(range=[2, 5], tickvals=ticks, ticktext=tt, title="Saat (turuncu bant: pompa çalışıyor)")
    return fig
