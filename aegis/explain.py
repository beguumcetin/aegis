"""Plain-Turkish alert text for the building manager. Numbers come from the models; this module only phrases them."""

from __future__ import annotations

import math
from typing import Any, Mapping

from .config import LABEL_TR, SHADOW_DAYS
from .types import BuildingConfig

VALVE_TEST_CONFIDENCE = 0.6


def fmt_num(x: float, decimals: int = 0) -> str:
    """Turkish number format: 1.700 and 2,5."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    s = f"{x:,.{decimals}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def _get(row: Any, key: str, default=0.0):
    try:
        v = row[key]
    except (KeyError, IndexError, TypeError):
        return default
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return default
    return v


def _round_lph(x: float) -> float:
    return round(x) if x >= 10 else round(x, 1)


def cost_text(low: float, high: float) -> str:
    """'ayda ~1.700 ₺' (midpoint rounded to 50) — range shown separately by cost_range_text."""
    mid = (low + high) / 2
    return f"ayda ~{fmt_num(round(mid / 50) * 50)} ₺"


def cost_range_text(low: float, high: float) -> str:
    return f"{fmt_num(round(low / 10) * 10)}–{fmt_num(round(high / 10) * 10)} ₺"


def build_alert(row: Mapping | Any, cfg: BuildingConfig) -> dict:
    """row: one DAILY_COLUMNS record (dict or Series). Returns the alert card content."""
    in_shadow = bool(_get(row, "in_shadow", False))
    alarm = bool(_get(row, "alarm", False))
    anomalous = bool(_get(row, "is_anomalous_night", False))
    day_index = int(_get(row, "day_index", 0))
    diagnosis = str(_get(row, "diagnosis", "normal"))
    conf = float(_get(row, "confidence", 1.0))
    lph = float(_get(row, "leak_lph_est", 0.0))
    low = float(_get(row, "cost_tl_month_low", 0.0))
    high = float(_get(row, "cost_tl_month_high", 0.0))
    starts = int(_get(row, "night_starts", 0))
    persisting = int(_get(row, "nights_persisting", 0))
    alarm_nights = int(_get(row, "alarm_streak", max(persisting, 1)))   # consecutive alarm nights incl. this one
    lo_band, hi_band = _get(row, "normal_low", float("nan")), _get(row, "normal_high", float("nan"))
    starts_outside = (not math.isnan(float(hi_band))) and (starts > hi_band or starts < lo_band)
    label_tr = LABEL_TR.get(diagnosis, diagnosis)
    out = dict(severity="ok", title="", summary="", diagnosis_text="", next_step="", show_valve_test=False)

    if in_shadow and not alarm:
        n = min(day_index + 1, SHADOW_DAYS)
        out.update(
            severity="shadow",
            title="Bina tanınıyor",
            summary=f"Bina tanınıyor (gölge mod, {n}/{SHADOW_DAYS} gün). Bu dönemde uyarı gönderilmez.",
            diagnosis_text="Sistem bu binanın normal gecesini öğreniyor.",
            next_step="Bir işlem gerekmiyor. Öğrenme tamamlanınca uyarılar başlar.",
        )
        return out

    if not alarm:
        if anomalous:
            out.update(
                severity="watch",
                title="İzleniyor",
                summary=(f"Dün gece pompa {starts} kez çalıştı; bu binanın normalinin dışında. " if starts_outside else
                         f"Dün gece pompa {starts} kez çalıştı (sayı normal aralıkta) ama çalışma süreleri ve "
                         f"aralıkları alışılmadık. ")
                        + f"Desen {max(persisting, 1)} gecedir görülüyor, henüz uyarı vermek için erken.",
                diagnosis_text=f"Olası neden: {label_tr.lower()} (güven %{round(conf * 100)}).",
                next_step="Şimdilik bir işlem gerekmiyor; izlemeye devam ediyoruz.",
            )
        else:
            out.update(
                severity="ok",
                title="Her şey normal",
                summary="Gece pompa sessiz; bu binanın normal aralığında.",
                diagnosis_text="Gizli kaçak belirtisi yok.",
                next_step="İzlemeye devam.",
            )
        return out

    # alarm
    out["severity"] = "alarm"
    out["show_valve_test"] = conf < VALVE_TEST_CONFIDENCE
    nights = f"{alarm_nights} gecedir" if alarm_nights > 1 else "dün gece başladı"
    if diagnosis == "leak":
        out.update(
            title="Olası gizli kaçak",
            summary=f"Olası gizli kaçak · ~{fmt_num(_round_lph(lph))} L/saat · {cost_text(low, high)} · "
                    f"Teşhis: {label_tr.lower()}",
            diagnosis_text=f"Gece pompa kimse su kullanmazken düzenli aralıklarla çalışıyor ({nights}, "
                           f"son gece {starts} kez). Bu, tesisatta sızan bir su olduğunu gösteriyor. "
                           f"Tahmini kayıp aylık {fmt_num(_get(row, 'water_m3_month'), 1)} m³ "
                           f"({cost_range_text(low, high)}).",
            next_step="Yarın sabah ve gece daire sayaçlarını okuyun; gece de dönen sayacı bulun. "
                      "Ortak alan rezervuarlarını ve vanalarını da kontrol edin.",
        )
    elif diagnosis == "check_valve":
        out.update(
            title="Olası çek valf arızası",
            summary=f"Pompa gereğinden sık çalışıyor · Teşhis: {label_tr.lower()} · kayıp enerji ve pompa yıpranması",
            diagnosis_text="Pompa durur durmaz basınç hızla düşüyor: su binadan çıkmıyor, depoya geri dönüyor. "
                           "Bu bir su kaçağı değil; ama pompa boşuna çalışıp enerji harcıyor.",
            next_step="Servis firmasından çek valf kontrolü isteyin.",
        )
    elif diagnosis == "tank_fault":
        out.update(
            title="Olası basınç tankı arızası",
            summary=f"Pompa sık çalışıp yıpranıyor · Teşhis: {label_tr.lower()}",
            diagnosis_text="Pompa gündüz de her küçük kullanımda çalışıyor; tank basıncı tutmuyor olabilir. "
                           "Sorun yalnız geceye ait değil.",
            next_step="Genleşme tankının ön basıncını ölçtürün (pompa kapalı, tank boşken). "
                      "Pompa sık çalışarak yıpranıyor.",
        )
    else:
        probs = {k: float(_get(row, f"p_{k}", 0.0)) for k in ("leak", "check_valve", "tank_fault")}
        best = max(probs, key=probs.get)
        out["show_valve_test"] = True
        out.update(
            title="Belirsiz gece deseni",
            summary=f"Gece deseni bu binanın normalinin dışında ama sebep net değil · en olası arıza: "
                    f"{LABEL_TR[best].lower()} (%{round(probs[best] * 100)})",
            diagnosis_text=f"Model normal kullanıma da %{round(conf * 100)} olasılık veriyor; tek seferlik bir "
                           f"kullanım olabilir. En olası arıza {LABEL_TR[best].lower()} "
                           f"(%{round(probs[best] * 100)}).",
            next_step="Gece 10 dakikalık vana testi yapın: pompa çıkış vanasını kapatıp basıncı izleyin.",
        )
    return out
