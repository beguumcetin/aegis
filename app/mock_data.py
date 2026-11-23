"""Schema-faithful MOCK data for the Aegis panel (used until A2 delivers data/demo + artifacts/metrics.json).

Run:  .venv/bin/python app/mock_data.py   -> writes data/demo_mock/
Also exposes `mock_simulate_and_score`, a stand-in for aegis.pipeline.simulate_and_score with the same return shape.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aegis import config as C  # noqa: E402
from aegis.physics import drawdown_volume_l, monthly_water_m3  # noqa: E402
from aegis.types import DAILY_COLUMNS, BuildingConfig, DayResult, DayScenario  # noqa: E402

MOCK_DIR = C.DATA_DIR / "demo_mock"

# (id, name, district, apartments, tank_l, cut_in, cut_out, has_pressure, episode(start_day, label, lph))
_BUILDINGS = [
    ("b01", "Papatya Apartmanı", "Kadıköy", 32, 100, 3.0, 4.5, True, (52, "leak", 43)),
    ("b02", "Gül Sitesi A Blok", "Çankaya", 48, 200, 3.2, 4.8, True, None),
    ("b03", "Lale Apartmanı", "Konak", 24, 80, 3.0, 4.5, True, (55, "check_valve", 0)),
    ("b04", "Menekşe Sitesi", "Nilüfer", 40, 150, 3.0, 4.6, True, (50, "tank_fault", 0)),
    ("b05", "Zambak Apartmanı", "Bornova", 16, 60, 2.8, 4.3, True, (59, "normal_unusual", 0)),
    ("b06", "Sümbül Apartmanı", "Çankaya", 20, 100, 3.0, 4.5, True, (40, "leak", 15)),
    ("b07", "Karanfil Sitesi", "Ataşehir", 56, 250, 3.0, 4.5, True, None),
    ("b08", "Nergis Apartmanı", "Beşiktaş", 28, 100, 3.0, 4.5, True, (57, "leak", 110)),
    ("b09", "Orkide Apartmanı", "Kartal", 12, 50, 3.0, 4.5, False, None),
    ("b10", "Çınar Sitesi", "Karşıyaka", 36, 120, 3.1, 4.6, False, (20, "leak", 30, 36)),
]


def mock_building(idx: int) -> BuildingConfig:
    b = _BUILDINGS[idx]
    return BuildingConfig(building_id=b[0], name=b[1], district=b[2], n_apartments=b[3], tank_volume_l=b[4],
                          cut_in_bar=b[5], cut_out_bar=b[6], precharge_bar=round(b[5] - 0.2, 1),
                          pump_max_flow_lph=9000.0, pump_shutoff_bar=b[6] + 1.5, has_pressure=b[7],
                          water_price_tl_m3=59.9)


def _softmax_probs(label: str, conf: float, rng, second: str | None = None) -> dict[str, float]:
    p = {k: (1 - conf) / 3 for k in C.LABELS}
    p[label] = conf
    if second:
        shift = (1 - conf) * 0.5
        p[second] += shift
        p[label] -= 0
    s = sum(p.values())
    return {k: v / s for k, v in p.items()}


def _night_events(cfg: BuildingConfig, n: int, label: str, rng) -> tuple[np.ndarray, np.ndarray]:
    """Pump runs inside 02:00-05:00 (seconds since midnight)."""
    t0, t1 = C.NIGHT_START_H * 3600, C.NIGHT_END_H * 3600
    if n <= 0:
        return np.zeros(0, np.int32), np.zeros(0, np.int32)
    if label == "leak":
        slots = np.linspace(t0, t1, n + 1)[:-1] + (t1 - t0) / n * rng.uniform(0.3, 0.9, n)
    else:
        slots = np.sort(rng.uniform(t0 + 300, t1 - 300, n))
    on = slots.astype(np.int32)
    run = rng.integers(18, 40, n)
    return on, (on + run).astype(np.int32)


def _pressure_trace(cfg: BuildingConfig, on: np.ndarray, off: np.ndarray, label: str, rng) -> np.ndarray:
    """1 Hz gauge pressure 02:00-05:00: slow decay between runs (fast if check valve), rise while the pump runs."""
    t0 = C.NIGHT_START_H * 3600
    n = C.NIGHT_SAMPLES
    p = np.full(n, cfg.cut_out_bar, dtype=float)
    rng_bar = cfg.cut_out_bar - cfg.cut_in_bar
    on_i, off_i = on - t0, off - t0
    cur = cfg.cut_out_bar
    pos = 0
    for k in range(len(on_i)):
        a, b = int(on_i[k]), int(off_i[k])
        seg = a - pos
        if seg > 0:
            if label == "check_valve":
                f = np.exp(-np.arange(seg) / max(seg / 4, 20))
                p[pos:a] = cfg.cut_in_bar + (cur - cfg.cut_in_bar) * f
            else:
                p[pos:a] = np.linspace(cur, cfg.cut_in_bar, seg, endpoint=False)
        run = max(b - a, 1)
        p[a:b] = np.linspace(cfg.cut_in_bar, cfg.cut_out_bar, run, endpoint=False)
        cur, pos = cfg.cut_out_bar, b
    if pos < n:
        slope = 0.00002 if len(on_i) == 0 else rng_bar / max(n - pos, 1) * 0.25
        p[pos:] = cur - slope * np.arange(n - pos)
    p += rng.normal(0, 0.008, n)
    return p.astype(np.float32)


def synthesize(cfg: BuildingConfig, day_specs: list[tuple[str, float]], start_date: str, seed: int):
    """day_specs: [(label, leak_lph)] per day, label in LABELS or 'normal_unusual'.
    Returns (daily DataFrame, list[DayResult])."""
    rng = np.random.default_rng(seed)
    dd = drawdown_volume_l(cfg.tank_volume_l, cfg.precharge_bar, cfg.cut_in_bar, cfg.cut_out_bar)
    d0 = datetime.strptime(start_date, "%Y-%m-%d").date()
    hi_band = 1 + int(cfg.n_apartments > 30)
    rows, results = [], []
    persisting = 0
    for i, (label, lph) in enumerate(day_specs):
        weekday = (d0 + timedelta(days=i)).weekday()
        true_label = "normal" if label == "normal_unusual" else label
        if label == "leak":
            starts = int(rng.poisson(max(lph * 3 / dd, 0.3)))
        elif label == "check_valve":
            starts = int(rng.poisson(4.5))
        elif label == "tank_fault":
            starts = int(rng.poisson(5.5))
        elif label == "normal_unusual":
            starts = int(rng.integers(3, 5))
        else:
            starts = int(rng.choice([0, 0, 1, 1, 2], p=[.35, .3, .15, .15, .05]))
        on, off = _night_events(cfg, starts, true_label, rng)
        pres = _pressure_trace(cfg, on, off, true_label, rng) if cfg.has_pressure else None
        results.append(DayResult(cfg.building_id, i, weekday, on, off, pres,
                                 DayScenario(label=true_label, leak_lph=float(lph) if true_label == "leak" else 0.0)))
        in_shadow = i < C.SHADOW_DAYS
        low, high = (np.nan, np.nan) if in_shadow else (0.0, float(hi_band))
        anomalous = (not in_shadow) and starts > high
        persisting = persisting + 1 if anomalous else 0
        alarm = bool(anomalous and persisting >= 3)
        score = float(starts / (high + 1)) if not in_shadow else float(starts / 3)
        # diagnosis probabilities
        if not anomalous:
            diag, conf = "normal", float(rng.uniform(0.88, 0.97))
            probs = _softmax_probs("normal", conf, rng)
        elif label == "normal_unusual":
            diag, conf = "normal", float(rng.uniform(0.62, 0.74))
            probs = _softmax_probs("normal", conf, rng, "leak")
        else:
            diag = true_label
            amb = true_label == "leak" and lph < 20
            conf = float(rng.uniform(0.45, 0.55)) if amb else float(rng.uniform(0.80, 0.93))
            probs = _softmax_probs(diag, conf, rng, "check_valve" if amb else None)
            conf = max(probs.values())
        est = 0.0
        if diag == "leak" and anomalous:
            est = max(0.0, starts * dd / 3 * float(rng.uniform(0.94, 1.06)))
        m3 = monthly_water_m3(est)
        rows.append(dict(
            building_id=cfg.building_id, day_index=i, date=str(d0 + timedelta(days=i)), weekday=weekday,
            night_starts=starts, night_run_s_mean=float((off - on).mean()) if starts else 0.0,
            normal_low=low, normal_high=high, anomaly_score=score, is_anomalous_night=bool(anomalous),
            nights_persisting=persisting, in_shadow=bool(in_shadow), alarm=alarm,
            rule_alarm=bool(starts > C.FIXED_RULE_NIGHT_STARTS),
            p_normal=probs["normal"], p_leak=probs["leak"], p_check_valve=probs["check_valve"],
            p_tank_fault=probs["tank_fault"], diagnosis=diag, confidence=float(conf), leak_lph_est=float(est),
            water_m3_month=float(m3), cost_tl_month_low=float(m3 * C.WATER_PRICE_TL_M3_LOW),
            cost_tl_month_high=float(m3 * C.WATER_PRICE_TL_M3_HIGH),
            true_label=true_label, true_leak_lph=float(lph) if true_label == "leak" else 0.0))
    return pd.DataFrame(rows, columns=DAILY_COLUMNS), results


def mock_simulate_and_score(models, cfg: BuildingConfig, schedule: list[DayScenario], seed: int, start_date: str):
    """Same return shape as aegis.pipeline.simulate_and_score (models ignored)."""
    specs = [(s.label, s.leak_lph) for s in schedule]
    return synthesize(cfg, specs, start_date, seed)


def _episode_specs(ep, n_days: int) -> list[tuple[str, float]]:
    specs = [("normal", 0.0)] * n_days
    if ep:
        end = ep[3] if len(ep) > 3 else n_days
        for d in range(ep[0], min(end, n_days)):
            specs[d] = (ep[1], float(ep[2]))
    return specs


def _mock_metrics() -> dict:
    labels = C.LABELS
    cm = [[188, 3, 1, 3], [4, 171, 6, 2], [2, 7, 79, 1], [3, 1, 2, 86]]
    per = {l: dict(precision=p, recall=r, f1=2 * p * r / (p + r)) for l, p, r in
           zip(labels, [.95, .94, .90, .93], [.96, .93, .89, .94])}
    bucket = {"5–20 L/saat": 6.1, "20–50 L/saat": 8.4, "50–100 L/saat": 11.0, "100–200 L/saat": 16.5}
    det = lambda med, mean, pct, fa: dict(median_delay_nights=med, mean_delay_nights=mean, detected_pct=pct,
                                          false_alarms_per_building_month=fa)
    return dict(
        mock=True, generated_at=datetime.now().isoformat(timespec="seconds"),
        data=dict(n_train=3000, n_val=500, n_test=500, n_days=60),
        detection=dict(model=det(3, 3.6, 96.0, 0.2), rule=det(6, 9.8, 71.0, 1.9),
                       rule_persistent=det(4, 5.2, 84.0, 0.7),
                       by_label={"leak": 3.0, "check_valve": 3.0, "tank_fault": 4.0},
                       by_leak_bucket={"5–20 L/saat": 5.0, "20–50 L/saat": 3.0, "50–100 L/saat": 3.0,
                                       "100–200 L/saat": 2.0}),
        diagnosis=dict(macro_f1=0.93, accuracy=0.94, per_class=per, confusion_matrix=cm, labels=labels),
        flow=dict(mae_lph_physics=14.2, mae_lph_model=8.7, mape_pct_model=17.5, by_bucket=bucket),
        thresholds=dict(alarm_persist_nights=3),
    )


def build_mock(out_dir: Path = MOCK_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfgs, dailies, events, pressures = [], [], [], {}
    for i in range(len(_BUILDINGS)):
        cfg = mock_building(i)
        df, res = synthesize(cfg, _episode_specs(_BUILDINGS[i][8], C.DEMO_N_DAYS), C.DEMO_START_DATE, 100 + i)
        cfgs.append(asdict(cfg))
        dailies.append(df)
        for r in res:
            for a, b in zip(r.pump_on_s, r.pump_off_s):
                events.append((cfg.building_id, r.day_index, int(a), int(b)))
            if r.night_pressure_bar is not None and r.day_index >= C.DEMO_N_DAYS - 30:
                pressures[f"{cfg.building_id}__{r.day_index}"] = r.night_pressure_bar.astype(np.float16)
    (out_dir / "buildings.json").write_text(json.dumps(cfgs, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.concat(dailies, ignore_index=True).to_parquet(out_dir / "daily.parquet", index=False)
    pd.DataFrame(events, columns=["building_id", "day_index", "on_s", "off_s"]).to_parquet(
        out_dir / "pump_events.parquet", index=False)
    np.savez_compressed(out_dir / "night_pressure.npz", **pressures)
    (out_dir / "metrics.json").write_text(json.dumps(_mock_metrics(), ensure_ascii=False, indent=1), encoding="utf-8")
    return out_dir


if __name__ == "__main__":
    print("written:", build_mock())
