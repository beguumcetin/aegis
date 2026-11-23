"""Screen 2 — live scenario: inject a fault in the simulator, the real model scores night by night."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import common as cm  # noqa: E402
import ui  # noqa: E402
from aegis.types import BuildingConfig, DayScenario  # noqa: E402
from common import C, build_alert, fmt_num  # noqa: E402

ui.setup()
p = ui.pal()
NOBAR = {"displayModeBar": False}

PRESET = BuildingConfig("live", 32, 100.0, 3.0, 4.5, 2.8, 9000.0, 6.0, True, 59.9, "Örnek apartman", "İstanbul")
FAULTS = {"leak": "Tesisat kaçağı", "check_valve": "Çek valf arızası", "tank_fault": "Basınç tankı arızası"}


@st.cache_resource(show_spinner=False)
def _real_pipeline():
    """Returns (models, simulate_and_score) or None when the real pipeline/artifacts are not available."""
    try:
        from aegis.pipeline import AegisModels, simulate_and_score
        return AegisModels.load(), simulate_and_score
    except Exception:
        return None


def run_scenario(cfg, schedule, seed):
    real = _real_pipeline()
    if real is not None:
        try:
            models, fn = real
            df, res = fn(models, cfg, schedule, seed, C.DEMO_START_DATE)
            return cm.add_derived(df.reset_index(drop=True)), res, False
        except Exception:
            pass
    from mock_data import mock_simulate_and_score
    df, res = mock_simulate_and_score(None, cfg, schedule, seed, C.DEMO_START_DATE)
    return cm.add_derived(df.reset_index(drop=True)), res, True


def make_schedule(label, lph, start_night, n_fault):
    normal = DayScenario()
    if label == "leak":
        fault = DayScenario(label="leak", leak_lph=float(lph), leak_mode="continuous")
    elif label == "check_valve":
        fault = DayScenario(label="check_valve", check_valve_burst_l=2.0, check_valve_seep_lph=12.0)
    else:
        fault = DayScenario(label="tank_fault", precharge_bar_actual=1.2)
    return [normal] * (start_night - 1) + [fault] * n_fault


badge = ""
live = st.session_state.get("live")
if live and live.get("mock"):
    badge = '<span class="ae-badge">örnek simülasyon</span>'
ui.topbar(f"Canlı <span>senaryo</span>{badge}",
          "Simülatörde bir arıza başlatın; gerçek model her geceyi skorlar. Uyarının hangi gece geldiğini izleyin.")

bundle = cm.load_bundle()
with st.container(key="controls"):
    c = st.columns([1.5, 1.3, 1.3, 1.1, 1.1, 0.9], vertical_alignment="bottom")
    names = ["Örnek apartman · 32 daire"] + [f"{b.name} · {b.district}" for b in bundle["buildings"].values()]
    pick = c[0].selectbox("Bina", names)
    fault = c[1].selectbox("Arıza türü", list(FAULTS), format_func=FAULTS.get)
    lph = c[2].slider("Kaçak büyüklüğü (L/saat)", 5, 200, 45, disabled=fault != "leak")
    start = c[3].slider("Arızanın başladığı gece", 15, 30, 21)
    n_fault = c[4].slider("Arızalı gece sayısı", 2, 14, 7)
    prepare = c[5].button("Senaryoyu hazırla", type="primary", width="stretch")

if prepare:
    cfg = PRESET if pick == names[0] else list(bundle["buildings"].values())[names.index(pick) - 1]
    sched = make_schedule(fault, lph, start, n_fault)
    df, res, is_mock = run_scenario(cfg, sched, seed=int(time.time()) % 10_000)
    st.session_state["live"] = dict(df=df, res=res, cfg=cfg, shown=min(start - 1, len(df)), mock=is_mock, start=start)
    live = st.session_state["live"]

if live is None:
    st.html(f'<div class="ae-card" style="padding:28px 30px"><div class="ae-title" style="font-size:1.2rem">Nasıl çalışır?</div>'
            f'<div class="ae-sub" style="font-size:.95rem;line-height:1.7">1. Arıza türünü ve büyüklüğünü seçin, '
            f'<b>Senaryoyu hazırla</b>ya basın.<br>2. Simülatör binayı saniye saniye çalıştırır; ilk geceler normaldir.<br>'
            f'3. <b>Sonraki gece</b> ya da <b>Hepsini oynat</b> ile geceleri ilerletin; model her sabah 05:00’te karar verir.<br>'
            f'4. Uyarı geldiği an sağdaki kart kırmızıya döner, tesisat şemasında arızalı parça yanıp söner.</div></div>')
    st.stop()

df, res, cfg = live["df"], live["res"], live["cfg"]
left, right = st.columns([2.1, 1.05], gap="medium")
with left:
    b = st.columns([0.9, 0.9, 0.8, 0.9, 3.2], vertical_alignment="center")
    nxt = b[0].button("Sonraki gece", width="stretch", disabled=live["shown"] >= len(df))
    play = b[1].button("Hepsini oynat", width="stretch", disabled=live["shown"] >= len(df))
    reset = b[2].button("Başa sar", width="stretch")
    b[3].toggle("Kural", key="live_rule", help="Sabit kuralın (gece > 3) alarmlarını üçgenle göster")
    status = b[4].empty()
    with st.container(key="card_live_nights"):
        st.html(ui.card_head("<b>Gece gece</b> · 02–05 arası pompa kalkışı",
                             ui.legend([(p["bar"], "normal"), (p["amber"], "olağandışı desen"), (p["red"], "uyarı")])))
        chart_ph = st.empty()
    with st.container(key="card_live_pressure"):
        p_head = st.empty()
        pressure_ph = st.empty()
with right:
    alert_ph = st.empty()
    with st.container(key="card_live_twin"):
        st.html(ui.card_head(f"<b>{cfg.name}</b> · tesisat şeması", f"{cfg.n_apartments} daire"))
        twin_ph = st.empty()

if reset:
    live["shown"] = live["start"] - 1
if nxt:
    live["shown"] = min(live["shown"] + 1, len(df))
x_range = [pd.Timestamp(df.date.iloc[0]) - pd.Timedelta(days=1), pd.Timestamp(df.date.iloc[-1]) + pd.Timedelta(days=1)]


def draw(shown: int) -> None:
    d = df.iloc[:shown]
    row = d.iloc[-1]
    alert = build_alert(row, cfg)
    first = d.index[d.alarm].min() if d.alarm.any() else None
    msg = (f"Gece <b>{shown}</b> / {len(df)} · arıza {live['start']}. gecede başladı · "
           + (f'<b style="color:{p["red"]}">uyarı {int(first) + 1}. gecede</b>' if first is not None else "henüz uyarı yok"))
    status.html(f'<div class="ae-note" style="font-size:.85rem">{msg}</div>')
    chart_ph.plotly_chart(ui.nights_chart(d, height=215, show_rule=st.session_state.get("live_rule", False),
                                          x_range=x_range), width="stretch", config=NOBAR, key=f"n{shown}")
    r = res[shown - 1]
    when = pd.Timestamp(row.date)
    p_head.html(ui.card_head(f"<b>{when.day} {cm.TR_MONTHS[when.month - 1]} gecesi</b> · basınç ve pompa",
                             ui.legend([(p["accent"], "basınç"), (p["amber"], "pompa çalışıyor")])))
    pressure_ph.plotly_chart(ui.pressure_chart(cfg, r.night_pressure_bar, r.pump_on_s, r.pump_off_s, height=165),
                             width="stretch", config=NOBAR, key=f"p{shown}")
    alert_ph.html(ui.alert_hero(row, cfg, alert, compact=True))
    twin_ph.html(ui.schematic(cfg, row, alert, max_w=380))


if play:
    for s in range(live["shown"] + 1, len(df) + 1):
        live["shown"] = s
        draw(s)
        if bool(df.alarm.iloc[s - 1]) and not df.alarm.iloc[: s - 1].any():
            st.toast("Uyarı gönderildi", icon=":material/notifications_active:")
            time.sleep(1.0)
        time.sleep(0.4)
else:
    draw(max(live["shown"], 1))
    s = live["shown"]
    if nxt and s >= 1 and df.alarm.iloc[s - 1] and not df.alarm.iloc[: s - 1].any():
        st.toast("Uyarı gönderildi", icon=":material/notifications_active:")
