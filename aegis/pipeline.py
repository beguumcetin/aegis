"""Scoring pipeline: DayResult list -> per-day table with types.DAILY_COLUMNS."""

from __future__ import annotations

import datetime as dt

import joblib
import numpy as np
import pandas as pd

from . import models, physics
from .config import ARTIFACTS_DIR, SHADOW_DAYS, WATER_PRICE_TL_M3_HIGH, WATER_PRICE_TL_M3_LOW
from .features import building_features
from .types import DAILY_COLUMNS, BuildingConfig, DayResult

MODEL_FILE = "aegis_models.joblib"


class AegisModels:
    def __init__(self, bundle: dict):
        self.bundle = bundle

    @classmethod
    def load(cls, artifacts_dir=ARTIFACTS_DIR):
        return cls(joblib.load(f"{artifacts_dir}/{MODEL_FILE}"))

    def save(self, artifacts_dir=ARTIFACTS_DIR):
        joblib.dump(self.bundle, f"{artifacts_dir}/{MODEL_FILE}")

    def predict(self, feats: pd.DataFrame) -> pd.DataFrame:
        return models.predict_table(self.bundle, feats)


def score_days(models_: AegisModels, cfg: BuildingConfig, days: list[DayResult], start_date: str) -> pd.DataFrame:
    feats = building_features(cfg, days)
    out = models_.predict(feats)
    d0 = dt.date.fromisoformat(start_date)
    out["date"] = [(d0 + dt.timedelta(days=int(i))).isoformat() for i in out["day_index"]]
    out["in_shadow"] = out["day_index"] < SHADOW_DAYS
    out["night_run_s_mean"] = out["night_run_s_mean"].fillna(0.0)
    out["leak_lph_est"] = np.where(out["diagnosis"] == "leak", out["leak_lph_model"], 0.0)
    out["water_m3_month"] = [physics.monthly_water_m3(v) for v in out["leak_lph_est"]]
    out["cost_tl_month_low"] = out["water_m3_month"] * WATER_PRICE_TL_M3_LOW
    out["cost_tl_month_high"] = out["water_m3_month"] * WATER_PRICE_TL_M3_HIGH
    return out[DAILY_COLUMNS].reset_index(drop=True)


def simulate_and_score(models_: AegisModels, cfg: BuildingConfig, schedule, seed: int, start_date: str):
    from .simulator import simulate_building
    days = simulate_building(cfg, schedule, seed)
    return score_days(models_, cfg, days, start_date), days
