"""Screen 1 — control room: fleet list, selected building's alert, night rhythm, last night's pressure, digital twin."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import common as cm  # noqa: E402
import ui  # noqa: E402
from common import C, build_alert, fmt_num  # noqa: E402

ui.setup()
p = ui.pal()

bundle = cm.load_bundle()
fleet = cm.fleet_table(bundle)
ids = list(bundle["buildings"])
bid = st.query_params.get("b", fleet.building_id.iloc[0])
if bid not in ids:
    bid = fleet.building_id.iloc[0]
cfg = bundle["buildings"][bid]
d = cm.building_days(bundle, bid)
last = d.iloc[-1]
alert = build_alert(last, cfg)

alarms = fleet[fleet.severity == "alarm"]
last_date = pd.Timestamp(d.date.iloc[-1])
badge = '<span class="ae-badge">örnek veri</span>' if bundle["is_mock"] else ""
ui.topbar(f"Ae<span>gis</span> kontrol merkezi{badge}",
          f"Hidrofor gece analizi · son gece: {last_date.day} {cm.TR_MONTHS[last_date.month - 1]} {last_date.year}, 02:00–05:00",
          ui.kpis([(fmt_num(len(fleet)), "izlenen bina"),
                   (f'<span style="color:{p["red"]}">{len(alarms)}</span> <small>/ {(fleet.severity == "watch").sum()} izleniyor</small>',
                    "aktif uyarı"),
                   (f"{fmt_num(round(alarms.monthly_tl.sum(), -1))} ₺", "aylık tahmini su kaybı"),
                   (f"{fmt_num(fleet.saved_m3.sum())} m³", "erken tespitle kurtarılan su")]))

left, mid, right = st.columns([1.1, 2.05, 1.05], gap="medium")

with left:
    hist = {b: g.night_starts.tail(14).tolist() for b, g in bundle["daily"].groupby("building_id")}
    with st.container(key="card_fleet"):
        st.html(ui.card_head("<b>Binalar</b> · öncelik sırasıyla", "son 14 gece")
                + ui.fleet_html(fleet, bundle["buildings"], bid, hist))
    with st.container(key="card_map"):
        st.plotly_chart(ui.turkey_map(fleet, bundle["buildings"], bid, height=130), width="stretch",
                        config={"displayModeBar": False})

with mid:
    st.html(ui.alert_hero(last, cfg, alert))
    d30 = d.tail(30).reset_index(drop=True)
    with st.container(key="card_nights"):
        st.html(ui.card_head("<b>Son 30 gece</b> · 02–05 arası pompa kalkışı",
                             ui.legend([(p["bar"], "normal"), (p["amber"], "olağandışı desen"), (p["red"], "uyarı"),
                                        ("rgba(45,212,191,.45)", "binanın normali")])))
        st.plotly_chart(ui.nights_chart(d30, height=165), width="stretch", config={"displayModeBar": False})
    ev = bundle["events"]
    ev = ev[(ev.building_id == bid) & (ev.day_index == int(last.day_index))]
    pressure = cm.get_pressure(bundle, bid, int(last.day_index)) if cfg.has_pressure else None
    with st.container(key="card_pressure"):
        hint = ui.pressure_hint(last)
        st.html(ui.card_head(f"<b>Dün gece basınç</b> · {hint}",
                             ui.legend([(p["accent"], "basınç"), (p["amber"], "pompa çalışıyor")])))
        st.plotly_chart(ui.pressure_chart(cfg, pressure, ev.on_s.values, ev.off_s.values, height=150),
                        width="stretch", config={"displayModeBar": False})

with right:
    with st.container(key="card_twin"):
        st.html(ui.card_head(f"<b>{cfg.name}</b> · tesisat şeması", cfg.district) + ui.schematic(cfg, last, alert))
    with st.container(key="card_diag"):
        st.html(ui.card_head("<b>Neden?</b> · 4 olası sebep", "LightGBM") + ui.prob_bars(last) + ui.why_list(last, cfg))
    with st.container(key="card_gain"):
        st.html(ui.card_head("<b>Kazanç</b> · bu bina", "simülasyon gerçeğine göre") + ui.gain_card(d, cfg))
