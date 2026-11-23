"""Hidrofor (booster pump + pressure tank) simulator that produces labelled days.

Each day is simulated independently, 00:00-24:00 at 1 s, starting with a full tank (p = cut_out).
Demand is generated with numpy (vectorised Poisson events); the pressure/pump loop is a numba kernel.
Pressures are GAUGE bar unless a name says _abs.
"""

from __future__ import annotations

import zlib
from functools import lru_cache
from typing import Optional

import numpy as np
from numba import njit

from .config import (
    NIGHT_END_H, NIGHT_SAMPLES, NIGHT_START_H, P_ATM_BAR, SECONDS_PER_DAY,
    WATER_PRICE_TL_M3_HIGH, WATER_PRICE_TL_M3_LOW,
)
from .types import BuildingConfig, DayResult, DayScenario

NIGHT_SLICE = slice(NIGHT_START_H * 3600, NIGHT_END_H * 3600)
MIN_RUN_S = 6                 # pump minimum run time (s)
LINE_STIFFNESS_BAR_PER_L = 2.0  # pressure collapse slope when the tank water side is empty
PRESSURE_STEP_BAR = 0.01


# --------------------------------------------------------------------------------------
# Building / schedule generation
# --------------------------------------------------------------------------------------
def pump_max_flow_for(n_apartments: int, cut_in_bar: float, cut_out_bar: float,
                      pump_shutoff_bar: float, lph_per_apartment: float = 75.0) -> float:
    """Pump flow at 0 bar so that the delivered flow at mid-band pressure is ~ lph_per_apartment*n + 900 L/h."""
    design = n_apartments * lph_per_apartment + 900.0
    p_mid = 0.5 * (cut_in_bar + cut_out_bar)
    return float(design / max(0.05, 1.0 - (p_mid / pump_shutoff_bar) ** 2))


def random_building(rng: np.random.Generator, building_id: str) -> BuildingConfig:
    n_apt = int(rng.integers(8, 65))
    tank = 60.0 * (n_apt / 16.0) ** 0.6 * float(np.exp(rng.normal(0.0, 0.35)))
    tank = float(np.clip(round(tank / 5.0) * 5.0, 50.0, 300.0))
    cut_in = round(float(rng.uniform(2.0, 4.0)), 1)
    cut_out = round(cut_in + float(rng.uniform(1.0, 2.0)), 1)
    precharge = round(cut_in - 0.2 + float(rng.normal(0.0, 0.05)), 2)
    shutoff = round(cut_out + float(rng.uniform(0.8, 2.0)), 1)
    lph_per_apt = float(rng.uniform(60.0, 95.0))
    qmax = pump_max_flow_for(n_apt, cut_in, cut_out, shutoff, lph_per_apt)
    return BuildingConfig(
        building_id=building_id, n_apartments=n_apt, tank_volume_l=tank,
        cut_in_bar=cut_in, cut_out_bar=cut_out, precharge_bar=precharge,
        pump_max_flow_lph=round(qmax, 0), pump_shutoff_bar=shutoff,
        has_pressure=bool(rng.random() < 0.7),
        water_price_tl_m3=round(float(rng.uniform(WATER_PRICE_TL_M3_LOW, WATER_PRICE_TL_M3_HIGH)), 2),
    )


def random_schedule(rng: np.random.Generator, cfg: BuildingConfig, n_days: int = 60) -> list[DayScenario]:
    sched = [DayScenario() for _ in range(n_days)]
    u = rng.random()
    if u < 0.40:
        fault = None
    else:
        fault = str(rng.choice(["leak", "check_valve", "tank_fault"], p=[0.5, 0.25, 0.25]))
    if fault is not None:
        onset = 0 if u >= 0.90 else int(rng.integers(15, max(16, n_days - 5 + 1)))
        if fault == "leak":
            lph = float(np.exp(rng.uniform(np.log(5.0), np.log(200.0))))
            mode = "continuous" if rng.random() < 0.7 else "intermittent"
            for d in range(onset, n_days):
                sched[d] = DayScenario(label="leak", leak_lph=lph, leak_mode=mode)
        elif fault == "check_valve":
            burst = float(rng.uniform(0.5, 4.0))
            seep = float(rng.uniform(2.0, 30.0))
            for d in range(onset, n_days):
                sched[d] = DayScenario(label="check_valve", check_valve_burst_l=burst,
                                       check_valve_seep_lph=seep)
        else:
            target = float(rng.uniform(0.3, 1.2))
            decline = int(rng.integers(3, 16))
            for d in range(onset, n_days):
                k = d - onset
                frac = min(1.0, (k + 1) / decline)
                pre = cfg.precharge_bar - (cfg.precharge_bar - target) * frac
                sched[d] = DayScenario(label="tank_fault", precharge_bar_actual=float(pre))
    for d in range(n_days):
        if sched[d].label == "normal" and rng.random() < 0.05:
            sched[d].unusual_night_use = True
    return sched


# --------------------------------------------------------------------------------------
# Demand model
# --------------------------------------------------------------------------------------
N_BINS = 144                      # 10-minute bins
BIN_S = 600
_HOURS = (np.arange(N_BINS) + 0.5) / 6.0

# name: (events per apartment per day @ 2.9 persons, night base weight, [(mu_h, sd_h, amp, morning?)])
_END_USES = {
    "toilet":     (14.0, 0.080, [(8.0, 1.0, 1.6, True), (13.0, 2.5, 0.6, False), (20.5, 1.8, 1.6, False)]),
    "faucet":     (16.0, 0.070, [(8.0, 1.0, 1.4, True), (13.0, 2.5, 0.7, False), (20.5, 1.8, 1.5, False)]),
    "kitchen":    (8.0, 0.004, [(8.0, 1.0, 0.8, True), (12.5, 1.2, 1.4, False), (19.5, 1.2, 1.8, False)]),
    "shower":     (2.0, 0.002, [(7.8, 1.0, 2.0, True), (13.0, 3.0, 0.2, False), (21.0, 1.5, 1.4, False)]),
    "washing":    (0.5, 0.0, [(10.0, 2.5, 1.0, False), (19.0, 2.0, 0.6, False)]),
    "dishwasher": (0.4, 0.0, [(21.5, 1.2, 1.0, False), (13.5, 1.0, 0.3, False)]),
}


@lru_cache(maxsize=None)
def _profile(name: str, weekend: bool):
    _, base, peaks = _END_USES[name]
    peak = np.zeros(N_BINS)
    for mu, sd, amp, morning in peaks:
        if weekend and morning:
            mu, sd = mu + 1.5, sd * 1.3
        peak += amp * np.exp(-0.5 * ((_HOURS - mu) / sd) ** 2)
    return peak, base


def building_habits(cfg: BuildingConfig) -> dict:
    """Stable per-building habit multipliers (derived from building_id, so identical across days)."""
    r = np.random.default_rng(zlib.crc32(cfg.building_id.encode()))
    return {
        "consumption": float(np.exp(r.normal(0.0, 0.15))),
        "persons": float(np.clip(r.normal(2.9, 0.25), 2.3, 3.5)),
        "night_owl": float(np.exp(r.normal(0.0, 0.45))),
        "noise_sigma_bar": float(r.uniform(0.01, 0.03)),
    }


def _end_use_events(name: str, starts: np.ndarray, rng: np.random.Generator):
    """Return (start, volume_l, flow_lps) arrays for one end-use type."""
    n = len(starts)
    if name == "toilet":
        return starts, np.full(n, 6.0), rng.uniform(0.09, 0.11, n)
    if name == "faucet":
        return starts, rng.uniform(1.0, 3.0, n), rng.uniform(0.08, 0.12, n)
    if name == "kitchen":
        return starts, rng.uniform(4.0, 14.0, n), rng.uniform(0.10, 0.14, n)
    if name == "shower":
        return starts, rng.uniform(40.0, 70.0, n), rng.uniform(0.13, 0.17, n)
    if name == "washing":      # 4 fills of ~12.5 L separated by 8-15 minutes
        offs = np.cumsum(np.concatenate([np.zeros((n, 1)), rng.uniform(480, 900, (n, 3))], axis=1), axis=1)
        s = (starts[:, None] + offs).ravel()
        return s, rng.uniform(10.0, 15.0, n * 4), rng.uniform(0.13, 0.17, n * 4)
    if name == "dishwasher":   # 2 fills of 6 L
        offs = np.stack([np.zeros(n), rng.uniform(900, 1500, n)], axis=1)
        s = (starts[:, None] + offs).ravel()
        return s, np.full(n * 2, 6.0), rng.uniform(0.09, 0.11, n * 2)
    raise ValueError(name)


def _unusual_night_events(rng: np.random.Generator):
    """A burst of legitimate but irregular night use: someone awake between 02:00 and 04:30."""
    t0, t1 = NIGHT_START_H * 3600, int(4.5 * 3600)
    s, v, q = [], [], []
    mode = int(rng.integers(0, 3))
    if mode == 0:      # several flushes + faucet
        k = int(rng.integers(4, 9))
        s += list(rng.uniform(t0, t1, k)); v += [6.0] * k; q += list(rng.uniform(0.09, 0.11, k))
        k2 = int(rng.integers(2, 5))
        s += list(rng.uniform(t0, t1, k2)); v += list(rng.uniform(1, 3, k2)); q += [0.1] * k2
    elif mode == 1:    # night shower
        s += [float(rng.uniform(t0, t1 - 600))]; v += [float(rng.uniform(40, 65))]; q += [float(rng.uniform(0.13, 0.17))]
        s += [s[0] + 700]; v += [6.0]; q += [0.1]
    else:              # washing machine around 03:00
        st = float(rng.uniform(2.6 * 3600, 3.4 * 3600))
        for k in range(4):
            s.append(st + k * float(rng.uniform(480, 900))); v.append(float(rng.uniform(10, 15))); q.append(0.15)
    return np.array(s), np.array(v), np.array(q)


def generate_demand(cfg: BuildingConfig, weekday: int, rng: np.random.Generator,
                    unusual_night_use: bool = False) -> np.ndarray:
    """Legit building demand in L/s, length 86400."""
    hab = building_habits(cfg)
    weekend = weekday >= 5
    day_mult = float(np.exp(rng.normal(0.0, 0.08)))
    gate = np.ones(N_BINS)
    gate[(_HOURS >= 0.5) & (_HOURS < 5.5)] = hab["night_owl"]
    scale = cfg.n_apartments * hab["persons"] / 2.9 * hab["consumption"] * day_mult
    S, V, Q = [], [], []
    for name, (count, _, _) in _END_USES.items():
        peak, base = _profile(name, weekend)
        prof = peak + base * gate
        lam = count * scale * prof / prof.sum()
        n_per_bin = rng.poisson(lam)
        bins = np.repeat(np.arange(N_BINS), n_per_bin)
        if bins.size == 0:
            continue
        starts = bins * BIN_S + rng.uniform(0, BIN_S, bins.size)
        s, v, q = _end_use_events(name, starts, rng)
        S.append(s); V.append(v); Q.append(q)
    if unusual_night_use:
        s, v, q = _unusual_night_events(rng)
        S.append(s); V.append(v); Q.append(q)
    n = SECONDS_PER_DAY
    if not S:
        return np.zeros(n)
    s = np.concatenate(S).astype(np.int64)
    v = np.concatenate(V)
    q = np.concatenate(Q)
    keep = (s >= 0) & (s < n)
    s, v, q = s[keep], v[keep], q[keep]
    dur = np.maximum(1, np.rint(v / q)).astype(np.int64)
    rate = v / dur
    e = np.minimum(s + dur, n)
    diff = np.bincount(s, weights=rate, minlength=n + 1) - np.bincount(e, weights=rate, minlength=n + 1)
    return np.cumsum(diff)[:n]


def generate_leak(scenario: DayScenario, rng: np.random.Generator) -> np.ndarray:
    """Leak flow in L/s, length 86400 (zeros unless label == 'leak')."""
    n = SECONDS_PER_DAY
    if scenario.label != "leak" or scenario.leak_lph <= 0:
        return np.zeros(n)
    mean_lps = scenario.leak_lph / 3600.0
    if scenario.leak_mode == "intermittent":
        out = np.zeros(n)
        period = rng.uniform(600, 2400)
        dur = rng.uniform(120, 300)
        t = rng.uniform(0, period)
        high = mean_lps * period / dur
        while t < n:
            a = int(t)
            b = int(min(n, t + dur))
            out[a:b] = high
            t += period * rng.uniform(0.85, 1.15)
        return out
    return mean_lps * (1.0 + 0.02 * rng.standard_normal(n))


# --------------------------------------------------------------------------------------
# Physics kernel
# --------------------------------------------------------------------------------------
@njit(cache=True)
def _kernel(demand, leak, tank_v, p0_abs, cut_in, cut_out, qmax_lps, shutoff, atm, min_run,
            burst_l, tau, seep_lps, line_k):
    n = demand.shape[0]
    p = np.empty(n)
    on_t = np.zeros(n // 4 + 2, np.int32)
    off_t = np.zeros(n // 4 + 2, np.int32)
    count = 0
    w = tank_v * (1.0 - p0_abs / (cut_out + atm))      # start full (p = cut_out)
    if w < 0.0:
        w = 0.0
    w_min = -(p0_abs - atm) / line_k
    pump_on = False
    run = 0
    since_stop = 1.0e9
    for t in range(n):
        if w > 0.0:
            pa = p0_abs * tank_v / (tank_v - w)
        else:
            pa = p0_abs + line_k * w
        pg = pa - atm
        if pg < 0.0:
            pg = 0.0
        p[t] = pg
        if pump_on:
            run += 1
            if pg >= cut_out and run >= min_run:
                pump_on = False
                off_t[count - 1] = t
                since_stop = 0.0
        else:
            if pg <= cut_in and count < on_t.shape[0]:
                pump_on = True
                on_t[count] = t
                off_t[count] = n - 1
                count += 1
                run = 0
        q = 0.0
        back = 0.0
        if pump_on:
            f = 1.0 - (pg / shutoff) ** 2
            if f > 0.0:
                q = qmax_lps * f
        else:
            if burst_l > 0.0 and since_stop < 8.0 * tau:
                back += burst_l / tau * np.exp(-since_stop / tau)
            if seep_lps > 0.0:
                back += seep_lps * np.sqrt(pg / cut_out)
            since_stop += 1.0
        w += q - demand[t] - leak[t] - back
        if w > tank_v * 0.98:
            w = tank_v * 0.98
        if w < w_min:
            w = w_min
    return p, on_t[:count].copy(), off_t[:count].copy()


@njit(cache=True)
def _jitter_events(on_t, off_t, jit_on, jit_off, n):
    """Apply +-1 s jitter keeping runs well-formed (on < off < next on, all within [0, n-1])."""
    k = on_t.shape[0]
    prev_off = -1
    for i in range(k):
        a = on_t[i] + jit_on[i]
        b = off_t[i] + jit_off[i]
        if a <= prev_off:
            a = prev_off + 1
        if b <= a:
            b = a + 1
        if b > n - 1:
            b = n - 1
        if a >= b:
            a = b - 1
        on_t[i] = a
        off_t[i] = b
        prev_off = b


def simulate_day(cfg: BuildingConfig, scenario: DayScenario, day_index: int, weekday: int,
                 rng: np.random.Generator) -> DayResult:
    n = SECONDS_PER_DAY
    hab = building_habits(cfg)
    demand = generate_demand(cfg, weekday, rng, scenario.unusual_night_use)
    leak = generate_leak(scenario, rng)
    precharge = cfg.precharge_bar
    if scenario.label == "tank_fault" and scenario.precharge_bar_actual is not None:
        precharge = scenario.precharge_bar_actual
    burst, seep = 0.0, 0.0
    if scenario.label == "check_valve":
        burst = scenario.check_valve_burst_l
        seep = scenario.check_valve_seep_lph / 3600.0
    tau = float(rng.uniform(5.0, 15.0))
    p, on_t, off_t = _kernel(
        demand, leak, float(cfg.tank_volume_l), float(precharge + P_ATM_BAR),
        float(cfg.cut_in_bar), float(cfg.cut_out_bar), cfg.pump_max_flow_lph / 3600.0,
        float(cfg.pump_shutoff_bar), float(P_ATM_BAR), MIN_RUN_S,
        float(burst), tau, float(seep), LINE_STIFFNESS_BAR_PER_L,
    )
    on_t = on_t.astype(np.int32)
    off_t = off_t.astype(np.int32)
    if on_t.size:
        _jitter_events(on_t, off_t, rng.integers(-1, 2, on_t.size).astype(np.int32),
                       rng.integers(-1, 2, on_t.size).astype(np.int32), n)
    night_p = None
    if cfg.has_pressure:
        seg = p[NIGHT_SLICE] + rng.normal(0.0, hab["noise_sigma_bar"], NIGHT_SAMPLES)
        night_p = (np.rint(seg / PRESSURE_STEP_BAR) * PRESSURE_STEP_BAR).astype(np.float32)
    return DayResult(
        building_id=cfg.building_id, day_index=day_index, weekday=weekday,
        pump_on_s=on_t, pump_off_s=off_t, night_pressure_bar=night_p, scenario=scenario,
        true_night_legit_l=float(demand[NIGHT_SLICE].sum()),
    )


def simulate_building(cfg: BuildingConfig, schedule: list[DayScenario], seed: int,
                      start_weekday: int = 0) -> list[DayResult]:
    out = []
    for d, sc in enumerate(schedule):
        rng = np.random.default_rng([int(seed), d])
        out.append(simulate_day(cfg, sc, d, (start_weekday + d) % 7, rng))
    return out
