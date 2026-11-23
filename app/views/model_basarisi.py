"""Screen 3 — how it works + how well it works, vs the fixed rule. One screen."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

import common as cm  # noqa: E402
import ui  # noqa: E402
from common import C, fmt_num  # noqa: E402

ui.setup()
p = ui.pal()
m, is_mock = cm.load_metrics()
det, dg, fl, data = m["detection"], m["diagnosis"], m["flow"], m["data"]
mod, rule, rp = det["model"], det["rule"], det.get("rule_persistent") or det["rule"]
NOBAR = {"displayModeBar": False}

badge = '<span class="ae-badge">örnek veri</span>' if is_mock else ""
ui.topbar(f"Model <span>başarısı</span>{badge}",
          f"{fmt_num(data['n_test'])} test binası × {fmt_num(data['n_days'])} gece · bu binalar eğitimde hiç görülmedi · "
          f"karşılaştırma: bugünkü sabit kural “gece {C.FIXED_RULE_NIGHT_STARTS}'ten fazla kalkış → alarm”",
          ui.kpis([(f"{fmt_num(data['n_train'])}", "eğitim binası"), (f"{fmt_num(data['n_val'])}", "eşik ayarı binası"),
                   (f"{fmt_num(data['n_test'])}", "test binası")]))

steps = [("1 · Veri", "Pompa çalış/dur + basınç", "Yeni sayaç yok; hidroforun zaten ürettiği veri, saniyede bir."),
         ("2 · Gösterge", "Her gün 40 gösterge", "Gece 02–05: kalkış sayısı, aralıkların düzenliliği, basınç düşüş hızı · gündüz: kısa çalışmalar."),
         ("3 · Normal mi?", "Binaya özel normal", "İlk 14 gün gölge mod: bina kendi normalini öğrenir · Isolation Forest."),
         ("4 · Neden?", "4 sebepten hangisi", "Kaçak, çek valf, tank arızası ya da normal kullanım · LightGBM."),
         ("5 · Ne kadar?", "L/saat → m³ → ₺", "Gaz yasasıyla fizik tahmini, üstüne öğrenilmiş düzeltme.")]
with st.container(key="card_flow"):
    st.html('<div class="ae-flow">' + "".join(
        f'<div class="ae-step"><div class="k">{k}</div><div class="t">{t}</div><div class="d">{d}</div></div>'
        for k, t, d in steps) + "</div>")

c1, c2, c3 = st.columns([1.15, 1, 1.05], gap="medium")
with c1:
    with st.container(key="card_fa"):
        ratio = rule["false_alarms_per_building_month"] / max(mod["false_alarms_per_building_month"], 1e-9)
        st.html(f'<div class="ae-hero"><div class="big">{fmt_num(ratio)}×</div><div class="txt">daha az yanlış alarm'
                f'<span>Bina başına ayda {fmt_num(rule["false_alarms_per_building_month"], 2)} yerine '
                f'{fmt_num(mod["false_alarms_per_building_month"], 2)}. Boşuna çalan alarma bir süre sonra kimse bakmaz.</span>'
                f'</div></div>')
        names = ["Sabit kural", "Kural + 2/3 gece", "Aegis"]
        vals = [rule["false_alarms_per_building_month"], rp["false_alarms_per_building_month"],
                mod["false_alarms_per_building_month"]]
        fig = go.Figure(go.Bar(y=names, x=vals, orientation="h", marker=dict(color=[p["gray"], p["gray"], p["accent"]],
                                                                             cornerradius=5),
                               text=[fmt_num(v, 2) for v in vals], textposition="outside", cliponaxis=False,
                               textfont=dict(color=p["ink"], size=13)))
        ui._layout(fig, 150, bargap=0.35)
        fig.update_xaxes(visible=False, range=[0, max(vals) * 1.2])
        fig.update_yaxes(showgrid=False, tickfont=dict(color=p["ink"], size=12.5))
        st.plotly_chart(fig, width="stretch", config=NOBAR)
        st.html('<div class="ae-note">yanlış alarm / bina / ay · test binaları</div>')

with c2:
    with st.container(key="card_cmp"):
        rows = [("Yakalanan arıza", f"%{fmt_num(mod['detected_pct'], 1)}", f"%{fmt_num(rule['detected_pct'], 1)}"),
                ("Tespit süresi (medyan)", f"{fmt_num(mod['median_delay_nights'])} gece", f"{fmt_num(rule['median_delay_nights'])} gece"),
                ("Yanlış alarm / bina-ay", fmt_num(mod["false_alarms_per_building_month"], 2),
                 fmt_num(rule["false_alarms_per_building_month"], 2)),
                ("Sebebi söyler mi?", f"F1 {fmt_num(dg['macro_f1'], 2)}", "hayır"),
                ("Kaçak miktarı", f"±{fmt_num(fl['mae_lph_model'])} L/saat", "hayır"),
                ("Orta-büyük kaçak (20+ L/saat)", "%100", "%100")]
        st.html(ui.card_head("<b>Yan yana</b>", "")
                + '<div class="ae-cmp"><span class="h"></span><span class="h" style="text-align:right">Aegis</span>'
                  '<span class="h" style="text-align:right">Sabit kural</span>'
                + "".join(f'<span class="m">{a}</span><span class="a">{b}</span><span class="b">{c}</span>' for a, b, c in rows)
                + '</div><div class="ae-note" style="margin-top:12px">Kural bir gece daha erken öter ama bunu '
                  'yanlış alarmla öder; Aegis 1–2 gece bekleyip emin olur ve sebebini söyler.</div>')

with c3:
    with st.container(key="card_cm"):
        st.html(ui.card_head("<b>Teşhis</b> · gerçek neden → modelin tahmini", f"doğruluk %{fmt_num(dg['accuracy'] * 100)}"))
        cmx = np.array(dg["confusion_matrix"], dtype=float)
        short = {"normal": "Normal", "leak": "Kaçak", "check_valve": "Çek valf", "tank_fault": "Tank"}
        names = [short.get(l, l) for l in dg["labels"]]
        norm = cmx / cmx.sum(axis=1, keepdims=True) * 100
        fig = go.Figure(go.Heatmap(z=norm, x=names, y=names, zmin=0, zmax=100, showscale=False, xgap=3, ygap=3,
                                   colorscale=[[0, p["surface2"]], [1, p["accent"]]],
                                   text=[[f"%{v:.0f}" for v in r] for r in norm], texttemplate="%{text}",
                                   textfont=dict(size=13),
                                   hovertemplate="Gerçek: %{y}<br>Tahmin: %{x}<br>%{z:.0f}%<extra></extra>"))
        ui._layout(fig, 228)
        fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=p["ink"]))
        fig.update_xaxes(side="top", tickfont=dict(color=p["ink"]))
        st.plotly_chart(fig, width="stretch", config=NOBAR)

b1, b2 = st.columns([2.2, 1.05], gap="medium")
with b1:
    with st.container(key="card_bucket"):
        st.html(ui.card_head("<b>Kaçak büyüklüğüne göre yakalama</b> · çubuk üstü: yakalanan % · medyan gece",
                             ui.legend([(p["accent"], "Aegis"), (p["gray"], "Sabit kural")])))
        bk = det.get("by_leak_bucket", {})
        fig = go.Figure()
        if "model" in bk:
            buckets = list(bk["model"])
            for name, key, color in (("Aegis", "model", p["accent"]), ("Sabit kural", "rule", p["gray"])):
                vals = [bk.get(key, {}).get(b, {}) for b in buckets]
                fig.add_bar(name=name, x=[f"{b} L/saat" for b in buckets], y=[v.get("detected_pct", 0) for v in vals],
                            marker=dict(color=color, cornerradius=5), textposition="outside", cliponaxis=False,
                            textfont=dict(color=p["ink"], size=11.5),
                            text=[f"%{fmt_num(v.get('detected_pct', 0))} · {fmt_num(v.get('median_delay_nights', 0))} gece"
                                  for v in vals])
        ui._layout(fig, 175, barmode="group", bargap=0.3, bargroupgap=0.08)
        fig.update_yaxes(range=[0, 125], ticksuffix="%", dtick=50)
        fig.update_xaxes(tickfont=dict(color=p["ink"], size=12))
        st.plotly_chart(fig, width="stretch", config=NOBAR)
with b2:
    with st.container(key="card_honest"):
        small = det.get("by_leak_bucket", {}).get("model", {}).get("5-20", {})
        _cm = np.array(dg["confusion_matrix"], dtype=float)
        _i = dg["labels"].index("check_valve")
        _row = _cm[_i] / _cm[_i].sum() * 100
        cv_recall = _row[_i]
        cv_as_normal, cv_as_leak = _row[dg["labels"].index("normal")], _row[dg["labels"].index("leak")]
        st.html(ui.card_head("<b>Dürüst not</b>", "")
                + '<ul class="ae-why">'
                  f'<li><b>Küçük kaçak</b> (5–20 L/saat) zayıf noktamız: %{fmt_num(small.get("detected_pct", 0))} yakalama, '
                  f'medyan {fmt_num(small.get("median_delay_nights", 0))} gece.</li>'
                  f'<li><b>Çek valf</b> günlerinde isabet %{fmt_num(cv_recall)}; geri kalanda '
                  f'%{fmt_num(cv_as_normal)} normal, %{fmt_num(cv_as_leak)} kaçak sanılıyor.</li>'
                  '<li>Veri <b>fizik tabanlı simülatörden</b>; sıradaki adım gerçek binada tek gecelik kova testiyle kalibrasyon.</li>'
                  '</ul>')
