"""Tiny fake DayResult factory (periodic pump events + linear pressure decay) for unit tests."""

from __future__ import annotations

import numpy as np

from aegis import physics
from aegis.config import NIGHT_SAMPLES
from aegis.types import BuildingConfig, DayResult, DayScenario


def fake_building(has_pressure=True, building_id="F01") -> BuildingConfig:
    return BuildingConfig(building_id=building_id, n_apartments=32, tank_volume_l=100.0, cut_in_bar=3.0,
                          cut_out_bar=4.5, precharge_bar=2.8, pump_max_flow_lph=9000.0, pump_shutoff_bar=6.0,
                          has_pressure=has_pressure)


def fake_day(cfg, day_index, leak_lph=0.0, check_valve=False, rng=None, run_s=20, weekday=None) -> DayResult:
    """Night: periodic starts if leak, else 0-1 random starts. Pressure: sawtooth with linear decay."""
    rng = rng or np.random.default_rng(day_index)
    p = np.empty(NIGHT_SAMPLES, dtype=np.float32)
    on, off = [], []
    t = 0
    cur = cfg.cut_out_bar
    drawdown = physics.drawdown_volume_l(cfg.tank_volume_l, cfg.precharge_bar, cfg.cut_in_bar, cfg.cut_out_bar)
    if leak_lph > 0:
        # decay rate at mid pressure from the gas law (inverse of leak_lph_from_dpdt)
        pm = (cfg.cut_in_bar + cfg.cut_out_bar) / 2
        dpdt = leak_lph / 3600.0 * physics.to_abs(pm) ** 2 / (physics.to_abs(cfg.precharge_bar) * cfg.tank_volume_l)
    else:
        dpdt = 0.00002
    while t < NIGHT_SAMPLES:
        # off period: decay until cut-in (or end of night)
        while t < NIGHT_SAMPLES and cur > cfg.cut_in_bar:
            if check_valve and t < NIGHT_SAMPLES and on and (t - (off[-1] - 7200)) < 15:
                cur -= 0.02
            else:
                cur -= dpdt
            p[t] = cur + rng.normal(0, 0.003)
            t += 1
        if t >= NIGHT_SAMPLES:
            break
        on.append(7200 + t)
        for _ in range(run_s):
            if t >= NIGHT_SAMPLES:
                break
            cur += (cfg.cut_out_bar - cfg.cut_in_bar) / run_s
            p[t] = cur + rng.normal(0, 0.003)
            t += 1
        off.append(7200 + t)
    if leak_lph == 0:
        keep = int(rng.integers(0, 2))
        on, off = on[:keep], off[:keep]
    # daytime: a start every ~40 min
    d_on = np.arange(7 * 3600, 23 * 3600, 2400)
    d_off = d_on + 40
    on_all = np.array([x for x in on if x < 7 * 3600] + list(d_on) + [x for x in on if x >= 7 * 3600], dtype=np.int32)
    off_all = np.array(off[:0] + list(d_off), dtype=np.int32)
    on_all = np.sort(np.concatenate([np.array(on, dtype=np.int32), d_on.astype(np.int32)]))
    off_all = np.sort(np.concatenate([np.array(off, dtype=np.int32), d_off.astype(np.int32)]))
    label = "leak" if leak_lph > 0 else ("check_valve" if check_valve else "normal")
    return DayResult(building_id=cfg.building_id, day_index=day_index,
                     weekday=(day_index % 7) if weekday is None else weekday,
                     pump_on_s=on_all, pump_off_s=off_all,
                     night_pressure_bar=p if cfg.has_pressure else None,
                     scenario=DayScenario(label=label, leak_lph=leak_lph))


def fake_days(cfg, n_days=30, leak_from=None, leak_lph=40.0, seed=0):
    rng = np.random.default_rng(seed)
    return [fake_day(cfg, i, leak_lph=leak_lph if (leak_from is not None and i >= leak_from) else 0.0, rng=rng)
            for i in range(n_days)]
