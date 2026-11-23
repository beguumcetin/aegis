import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import common as cm  # noqa: E402
from common import C, PAL, build_alert, fmt_num  # noqa: E402

cm.setup()

import plotly.graph_objects as go  # noqa: E402

bundle = cm.load_bundle()
cm.header("Teşhis detayı", "Pompa neden sık çalışıyor? Dört olası nedenin olasılıkları", bundle["is_mock"])
bid = cm.building_picker(bundle)
cfg = bundle["buildings"][bid]
d = cm.building_days(bundle, bid)
last = d.iloc[-1]
alert = build_alert(last, cfg)

left, right = st.columns([3, 2])
with left:
    probs = {k: float(last[f"p_{k}"]) for k in C.LABELS}
    order = sorted(C.LABELS, key=lambda k: probs[k])
    top = max(probs, key=probs.get)
    fig = go.Figure(go.Bar(
        y=[C.LABEL_TR[k] for k in order], x=[probs[k] * 100 for k in order], orientation="h",
        marker_color=[PAL["blue"] if k == top else PAL["sky"] for k in order],
        text=[f"%{probs[k] * 100:.0f}" for k in order], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.0f}%<extra></extra>"))
    cm.base_layout(fig, 300, showlegend=False)
    fig.update_xaxes(range=[0, 110], title="Olasılık (%)", showgrid=True, gridcolor="#EAF0F6")
    fig.update_yaxes(showgrid=False)
    st.plotly_chart(fig, use_container_width=True)
with right:
    st.markdown("##### Neden bu teşhis?")
    band = "" if pd.isna(last.normal_high) else f" (bu binanın normali {fmt_num(last.normal_low)}–{fmt_num(last.normal_high)})"
    st.markdown(f"- Dün gece pompa **{int(last.night_starts)}** kez çalıştı{band}.\n"
                f"- Olağandışı desen **{int(last.nights_persisting)}** gecedir sürüyor.\n"
                f"- Model güveni: **%{round(last.confidence * 100)}**.")
    st.write(alert["diagnosis_text"])
    if st.session_state.get("show_truth"):
        st.caption(f"Gerçek (simülasyon): {C.LABEL_TR.get(last.true_label, last.true_label)}")

if alert["show_valve_test"]:
    st.markdown(
        '<div class="valve"><b>10 dakikalık vana testi</b><br>Model bu teşhisten tam emin değil. Gece pompa çıkış vanasını '
        '10 dakika kapatıp basıncı izleyin. Basınç düşmeye devam ederse kaçak binada; düşmüyorsa sorun çek valftedir. '
        'Sonucu aşağıdaki düğmelerle bildirin, sistem öğrensin.</div>', unsafe_allow_html=True)
    st.write("")

st.markdown("##### Geri bildirim")
st.caption("Cevabınız modelin bu bina için öğrenmesine yardımcı olur.")
b = st.columns([1, 1, 1, 3])
for col, (label, value, kind) in zip(b[:3], [("Kaçak bulundu", "leak_found", "primary"),
                                             ("Yanlış alarm", "false_alarm", "secondary"),
                                             ("Onarıldı", "repaired", "secondary")]):
    if col.button(label, type=kind, key=f"fb_{value}", use_container_width=True):
        cm.save_feedback(bid, int(last.day_index), value)
        st.toast(f"Geri bildirim kaydedildi: {label}", icon=":material/check_circle:")
