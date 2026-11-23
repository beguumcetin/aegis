import numpy as np

from aegis.explain import build_alert, fmt_num
from aegis.types import BuildingConfig

CFG = BuildingConfig("b1", 32, 100, 3.0, 4.5, 2.8, 9000, 6.0, name="Papatya Apt.")


def row(**kw):
    base = dict(day_index=30, in_shadow=False, alarm=False, is_anomalous_night=False, night_starts=0,
                nights_persisting=0, diagnosis="normal", confidence=0.95, leak_lph_est=0.0,
                water_m3_month=0.0, cost_tl_month_low=0.0, cost_tl_month_high=0.0)
    base.update(kw)
    return base


def test_fmt_num():
    assert fmt_num(1700) == "1.700"
    assert fmt_num(2.5, 1) == "2,5"
    assert fmt_num(float("nan")) == "–"


def test_leak_alarm():
    a = build_alert(row(alarm=True, is_anomalous_night=True, night_starts=5, nights_persisting=3, diagnosis="leak",
                        confidence=0.9, leak_lph_est=43.2, water_m3_month=31.1,
                        cost_tl_month_low=1650, cost_tl_month_high=2080), CFG)
    assert a["severity"] == "alarm"
    assert "43 L/saat" in a["summary"] and "1.850" in a["summary"]
    assert "sayaç" in a["next_step"]
    assert not a["show_valve_test"]


def test_low_confidence_valve_test():
    a = build_alert(row(alarm=True, diagnosis="leak", confidence=0.45, leak_lph_est=20,
                        cost_tl_month_low=700, cost_tl_month_high=900), CFG)
    assert a["show_valve_test"]


def test_other_causes_and_states():
    assert "çek valf" in build_alert(row(alarm=True, diagnosis="check_valve"), CFG)["next_step"].lower()
    assert "ön basıncı" in build_alert(row(alarm=True, diagnosis="tank_fault"), CFG)["next_step"]
    assert build_alert(row(), CFG)["severity"] == "ok"
    assert build_alert(row(is_anomalous_night=True, night_starts=4, nights_persisting=1), CFG)["severity"] == "watch"
    s = build_alert(row(in_shadow=True, day_index=4), CFG)
    assert s["severity"] == "shadow" and "5/14" in s["summary"]


def test_nan_tolerant_and_no_undrinkable():
    a = build_alert(row(alarm=True, diagnosis="leak", leak_lph_est=np.nan, cost_tl_month_low=np.nan), CFG)
    assert "içilmez" not in " ".join(str(v) for v in a.values())
