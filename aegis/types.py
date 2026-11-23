"""Data contracts shared by simulator, models and panel.

Pressures are GAUGE bar unless a name says _abs. Times are seconds since 00:00 of the day.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class BuildingConfig:
    building_id: str
    n_apartments: int              # 8..64
    tank_volume_l: float           # expansion (pressure) tank, 50..300
    cut_in_bar: float              # pump starts at or below this (gauge), e.g. 3.0
    cut_out_bar: float             # pump stops at or above this (gauge), e.g. 4.5
    precharge_bar: float           # nominal healthy tank pre-charge (gauge), ~cut_in - 0.2
    pump_max_flow_lph: float       # flow at 0 bar gauge
    pump_shutoff_bar: float        # gauge head at zero flow, > cut_out_bar
    has_pressure: bool = True      # False = "Seviye 1": only pump on/off events available
    water_price_tl_m3: float = 59.9
    name: str = ""                 # display name for the panel, e.g. "Papatya Apt."
    district: str = ""             # display, e.g. "Kadıköy"


@dataclass
class DayScenario:
    """Ground truth injected into one simulated day. One label per day."""
    label: str = "normal"                   # one of config.LABELS
    leak_lph: float = 0.0                   # leak: mean leak flow, 5..200 L/h
    leak_mode: str = "continuous"           # "continuous" | "intermittent"
    precharge_bar_actual: Optional[float] = None  # tank_fault: actual (lowered) pre-charge
    check_valve_burst_l: float = 0.0        # check_valve: volume flowing back right after each stop
    check_valve_seep_lph: float = 0.0       # check_valve: steady back-seepage while pump is off (at cut_out)
    unusual_night_use: bool = False         # normal label but extra legit night use (false-alarm bait)


@dataclass
class DayResult:
    building_id: str
    day_index: int                          # 0-based within the simulated period
    weekday: int                            # 0=Monday
    pump_on_s: np.ndarray                   # int32, start times of pump runs within the day
    pump_off_s: np.ndarray                  # int32, matching stop times (same length)
    night_pressure_bar: Optional[np.ndarray]  # float32, 1 Hz gauge, 02:00-05:00 (NIGHT_SAMPLES); None if no sensor
    scenario: DayScenario = field(default_factory=DayScenario)
    true_night_legit_l: float = 0.0         # legit (non-fault) consumption during 02-05, for analysis

    @property
    def true_label(self) -> str:
        return self.scenario.label

    @property
    def true_leak_lph(self) -> float:
        return self.scenario.leak_lph if self.scenario.label == "leak" else 0.0


# Columns of the per-day scored table produced by aegis.pipeline.score_days
# and consumed by the panel (data/demo/daily.parquet has exactly these).
DAILY_COLUMNS = [
    "building_id", "day_index", "date", "weekday",
    "night_starts", "night_run_s_mean",
    "normal_low", "normal_high",           # building's learned normal band for night_starts (NaN in shadow)
    "anomaly_score",                        # >= 1.0 means outside the building's normal
    "is_anomalous_night",                   # bool
    "nights_persisting",                    # consecutive anomalous nights up to this day
    "in_shadow",                            # bool, day_index < SHADOW_DAYS
    "alarm",                                # bool, our system's alert state for this day
    "rule_alarm",                           # bool, fixed rule (night_starts > 3)
    "p_normal", "p_leak", "p_check_valve", "p_tank_fault",
    "diagnosis", "confidence",              # argmax label and its probability
    "leak_lph_est",                         # 0 unless diagnosis == leak
    "water_m3_month", "cost_tl_month_low", "cost_tl_month_high",
    "true_label", "true_leak_lph",          # ground truth (simulation only; panel hides by default)
]
