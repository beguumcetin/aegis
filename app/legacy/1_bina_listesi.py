import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import common as cm  # noqa: E402
from common import C, PAL, build_alert, fmt_num  # noqa: E402

cm.setup()

bundle = cm.load_bundle()
mock = bundle["is_mock"]
cm.header("Bina listesi", "Servis firması görünümü · tüm binalar, öncelik sırasıyla", mock)

fleet = cm.fleet_table(bundle)
alarms = fleet[fleet.severity == "alarm"]
total_loss = alarms.monthly_tl.sum()
saved_m3 = fleet.saved_m3.sum()
saved_lo, saved_hi = fleet.saved_lo.sum(), fleet.saved_hi.sum()

k = st.columns(4)
k[0].markdown(cm.kpi("Bina sayısı", fmt_num(len(fleet)), "izlenen bina"), unsafe_allow_html=True)
k[1].markdown(cm.kpi("Aktif uyarı", fmt_num(len(alarms)), f"{(fleet.severity == 'watch').sum()} bina izleniyor"),
              unsafe_allow_html=True)
k[2].markdown(cm.kpi("Toplam aylık kayıp", f"{fmt_num(round(total_loss, -1))} ₺", "aktif uyarılardaki tahmini kayıp"),
              unsafe_allow_html=True)
k[3].markdown(cm.kpi("Kurtarılan su (tahmini)", f"{fmt_num(saved_m3)} m³",
                     f"≈ {cm.cost_range_text(saved_lo, saved_hi)} · tahmini"), unsafe_allow_html=True)
st.write("")

show_truth = st.session_state.get("show_truth", False)
rows = []
for _, f in fleet.iterrows():
    r, a = f.row, f.alert
    if a["severity"] == "shadow":
        diag = f'Öğreniyor ({min(int(r.day_index) + 1, C.SHADOW_DAYS)}/{C.SHADOW_DAYS} gün)'
    elif a["severity"] == "ok":
        diag = "Normal kullanım"
    else:
        diag = C.LABEL_TR.get(r.diagnosis, r.diagnosis)
    lph = f'{fmt_num(r.leak_lph_est)}' if r.leak_lph_est > 0 and a["severity"] != "shadow" else "–"
    cost = f'{fmt_num(round(f.monthly_tl, -1))} ₺' if f.monthly_tl > 0 else "–"
    nights = f"{int(r.nights_persisting)} gece" if r.nights_persisting > 0 else "–"
    truth = f'<td>{C.LABEL_TR.get(r.true_label, r.true_label)}</td>' if show_truth else ""
    rows.append(f'<tr><td>{cm.light(a["severity"])}</td><td><b>{f["name"]}</b><div class="sub">{f.district} · '
                f'{bundle["buildings"][f.building_id].n_apartments} daire</div></td><td>{diag}</td>'
                f'<td class="num">{lph}</td><td class="num">{cost}</td><td class="num">{nights}</td>{truth}</tr>')
th_truth = "<th>Gerçek (sim.)</th>" if show_truth else ""
st.markdown('<table class="fleet"><thead><tr><th>Durum</th><th>Bina</th><th>Teşhis</th>'
            '<th class="num">L/saat</th><th class="num">Aylık ₺</th><th class="num">Süren gece</th>'
            f'{th_truth}</tr></thead><tbody>{"".join(rows)}</tbody></table>', unsafe_allow_html=True)

st.write("")
c1, c2, _ = st.columns([2, 1, 3])
with c1:
    pick = cm.building_picker(bundle)
with c2:
    st.write("")
    st.write("")
    if st.button("Bina özetini aç", type="primary"):
        st.switch_page(cm.PAGES["summary"])
st.caption("Sıralama: önce uyarılar, sonra izlenenler; kendi içinde aylık ₺ kayba göre.")
