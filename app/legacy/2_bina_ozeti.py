import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import common as cm  # noqa: E402
from common import C, PAL, build_alert, fmt_num  # noqa: E402

cm.setup()

bundle = cm.load_bundle()
cm.header("Bina özeti", "Yönetici görünümü · durum, uyarı ve kurtarılan su", bundle["is_mock"])
bid = cm.building_picker(bundle)
cfg = bundle["buildings"][bid]
d = cm.building_days(bundle, bid)
last = d.iloc[-1]
alert = build_alert(last, cfg)

st.markdown(f'<div style="font-size:1.15rem;margin:.4rem 0 .8rem">{cm.light(alert["severity"])}'
            f' &nbsp;{cfg.name} · {cfg.district}</div>', unsafe_allow_html=True)
cm.alert_card(alert)
if st.session_state.get("show_truth"):
    st.caption(f"Gerçek (simülasyon): {C.LABEL_TR.get(last.true_label, last.true_label)}"
               + (f" · {fmt_num(last.true_leak_lph)} L/saat" if last.true_leak_lph > 0 else ""))
st.write("")

m3, lo, hi = cm.saved_water(last, cfg)
left, right = st.columns(2)
with left:
    if m3 > 0:
        sub = (f"{int(last.nights_persisting)}. gecede yakalandı; sistem olmasaydı kaçak ortalama "
               f"{C.TYPICAL_DETECTION_DAYS_WITHOUT_SYSTEM} gün sonra fark edilecekti.")
    else:
        sub = "Şu an aktif bir kaçak yok; kaçak yakalandığında sayaç başlar."
    st.markdown(f'<div class="card"><div class="kpi-label">Kurtarılan su <b>(tahmini)</b></div>'
                f'<div class="kpi-value">{fmt_num(m3, 1)} m³</div>'
                f'<div style="font-size:1.1rem;color:{PAL["blue"]};font-weight:600">≈ {cm.cost_range_text(lo, hi)}</div>'
                f'<div class="small-note" style="margin-top:.5rem">{sub}</div></div>', unsafe_allow_html=True)
with right:
    level = "Seviye 2 · basınç verisi var" if cfg.has_pressure else "Seviye 1 · yalnız çalışma/durma verisi"
    st.markdown(
        f'<div class="card"><div class="kpi-label">Bina bilgileri</div><div class="const" style="margin-top:.5rem">'
        f'<div><span>Daire sayısı</span><b>{cfg.n_apartments}</b></div>'
        f'<div><span>Basınç tankı</span><b>{fmt_num(cfg.tank_volume_l)} L</b></div>'
        f'<div><span>Açma / kapama basıncı</span><b>{fmt_num(cfg.cut_in_bar, 1)} / {fmt_num(cfg.cut_out_bar, 1)} bar</b></div>'
        f'<div><span>Veri seviyesi</span><b>{level}</b></div></div></div>', unsafe_allow_html=True)

st.write("")
k = st.columns(3)
band = "–" if pd.isna(last.normal_high) else f"{fmt_num(last.normal_low)}–{fmt_num(last.normal_high)}"
k[0].markdown(cm.kpi("Dün gece pompa çalışma sayısı", fmt_num(last.night_starts), "02:00–05:00"), unsafe_allow_html=True)
k[1].markdown(cm.kpi("Bu binanın normali", band, "öğrenilen aralık"), unsafe_allow_html=True)
k[2].markdown(cm.kpi("Süren gece", fmt_num(last.nights_persisting), "art arda olağandışı gece"), unsafe_allow_html=True)
