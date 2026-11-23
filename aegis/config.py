"""Shared constants for Aegis."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DEMO_DIR = DATA_DIR / "demo"
ARTIFACTS_DIR = ROOT / "artifacts"
FIGURES_DIR = ROOT / "reports" / "figures"

# Physics
P_ATM_BAR = 1.013  # gauge -> absolute: p_abs = p_gauge + P_ATM_BAR
SECONDS_PER_DAY = 86_400

# Time windows (hours, local time, [start, end))
NIGHT_START_H = 2
NIGHT_END_H = 5
NIGHT_HOURS = NIGHT_END_H - NIGHT_START_H
NIGHT_SAMPLES = NIGHT_HOURS * 3600  # 1 Hz pressure samples stored per night
DAY_START_H = 7
DAY_END_H = 23

# Cold start
SHADOW_DAYS = 14  # days 0..13: learn the building, no alerts (unless extreme)

# Labels (order is the model's class order everywhere)
LABELS = ["normal", "leak", "check_valve", "tank_fault"]
LABEL_TR = {
    "normal": "Normal kullanım",
    "leak": "Tesisat kaçağı",
    "check_valve": "Çek valf arızası",
    "tank_fault": "Basınç tankı arızası",
}

# Baseline we compare against
FIXED_RULE_NIGHT_STARTS = 3  # alarm if night pump starts > 3

# Water tariff (İSKİ 2026 konut, TL/m3) — low/high band used for TL ranges
WATER_PRICE_TL_M3_LOW = 52.88
WATER_PRICE_TL_M3_HIGH = 66.91

# Typical detection time without the system (bill / complaint), used for "saved water"
TYPICAL_DETECTION_DAYS_WITHOUT_SYSTEM = 60

# Demo calendar: day_index 0 maps to this date; 60 days ends on 2026-11-23
DEMO_START_DATE = "2026-09-25"
DEMO_N_DAYS = 60
