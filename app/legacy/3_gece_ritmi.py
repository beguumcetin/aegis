import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import common as cm  # noqa: E402
from common import C, PAL, build_alert, fmt_num  # noqa: E402

cm.setup()

bundle = cm.load_bundle()
cm.header("Gece ritmi", "Son 30 gece · pompa gece kaç kez çalıştı, bu bina için normal mi?", bundle["is_mock"])
bid = cm.building_picker(bundle)
cfg = bundle["buildings"][bid]
d = cm.building_days(bundle, bid).tail(30).reset_index(drop=True)

show_rule = st.toggle("Sabit kural ile karşılaştır (gece 3'ten fazla çalışırsa alarm)", value=False)
fig = cm.night_bar_chart(d, show_rule=show_rule, show_truth=st.session_state.get("show_truth", False))
st.plotly_chart(fig, use_container_width=True)
st.caption("Yeşil bant: bu binanın öğrenilmiş normal aralığı (ilk 14 gün öğrenme dönemidir, bant yoktur). "
           "Sarı: olağandışı gece · kırmızı: uyarı verilen gece.")

st.markdown("#### Gece ayrıntısı")
labels = {int(r.day_index): f"{cm.fmt_date(r.date)} · {int(r.night_starts)} kez çalıştı" for r in d.itertuples()}
options = list(labels)
night = st.selectbox("Gece seçin", options, index=len(options) - 1, format_func=labels.get, label_visibility="collapsed")
ev = bundle["events"]
ev = ev[(ev.building_id == bid) & (ev.day_index == night)]
pressure = cm.get_pressure(bundle, bid, night) if cfg.has_pressure else None
if pressure is None:
    st.info("Seviye 1: yalnız çalışma/durma verisi" if not cfg.has_pressure
            else "Bu gece için basınç kaydı yok; yalnız çalışma/durma anları gösteriliyor.")
    st.plotly_chart(cm.pressure_figure(cfg, None, ev.on_s.values, ev.off_s.values, height=170),
                    use_container_width=True)
else:
    st.plotly_chart(cm.pressure_figure(cfg, pressure, ev.on_s.values, ev.off_s.values), use_container_width=True)
    st.caption("Mavi çizgi: tesisat basıncı. Pompa açma basıncına inince çalışır; kaçak varsa basınç yavaş ve düzenli düşer.")
