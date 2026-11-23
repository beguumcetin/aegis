import time

import numpy as np

from aegis import physics
from aegis.config import NIGHT_SAMPLES
from aegis.simulator import (
    generate_demand, pump_max_flow_for, random_building, random_schedule,
    simulate_building, simulate_day,
)
from aegis.types import BuildingConfig, DayScenario

N0, N1 = 2 * 3600, 5 * 3600


def make_cfg(n=32, tank=100.0, cut_in=3.0, cut_out=4.5, pre=2.8, shutoff=6.0, has_pressure=True, bid="TEST-1"):
    return BuildingConfig(bid, n, tank, cut_in, cut_out, pre,
                          pump_max_flow_for(n, cut_in, cut_out, shutoff), shutoff, has_pressure)


def night_starts(r):
    return int(((r.pump_on_s >= N0) & (r.pump_on_s < N1)).sum())


def test_normal_volume_and_night_starts():
    cfg = make_cfg(tank=150.0)
    rng = np.random.default_rng(1)
    vols = [generate_demand(cfg, d % 7, rng).sum() / cfg.n_apartments for d in range(30)]
    assert 250 <= np.mean(vols) <= 450, np.mean(vols)
    res = simulate_building(cfg, [DayScenario()] * 30, seed=11)
    ns = np.array([night_starts(r) for r in res])
    print(f"\n[1] L/apt/day mean={np.mean(vols):.0f} (min {min(vols):.0f}, max {max(vols):.0f}); "
          f"night starts mean={ns.mean():.2f} median={np.median(ns):.0f} max={ns.max()}")
    assert ns.mean() <= 5 and np.median(ns) <= 4


def test_leak_adds_about_five_starts():
    cfg = make_cfg()
    n = 40
    normal = simulate_building(cfg, [DayScenario()] * n, seed=21)
    leak = simulate_building(cfg, [DayScenario("leak", leak_lph=43.0)] * n, seed=21)
    a = np.mean([night_starts(r) for r in normal])
    b = np.mean([night_starts(r) for r in leak])
    print(f"\n[2] night starts normal={a:.2f} leak43={b:.2f} diff={b - a:.2f}")
    assert 3.0 <= b - a <= 7.0


def _quiet_windows(r, cfg, pre, win=300, skip=60):
    p = r.night_pressure_bar.astype(float)
    busy = np.zeros(NIGHT_SAMPLES, bool)
    for a, b in zip(r.pump_on_s, r.pump_off_s):
        busy[max(0, a - N0 - 5):max(0, b - N0 + skip)] = True
    out = []
    t = 0
    while t + win < NIGHT_SAMPLES:
        if not busy[t:t + win].any():
            x = np.arange(win)
            seg = p[t:t + win]
            slope = np.polyfit(x, seg, 1)[0]
            out.append(float(physics.leak_lph_from_dpdt(cfg.tank_volume_l, pre, seg.mean(), slope)))
            t += win
        else:
            t += 30
    return out


def test_leak_recovered_from_pressure_slope():
    cfg = make_cfg()
    res = simulate_building(cfg, [DayScenario("leak", leak_lph=43.0)] * 20, seed=31)
    est = np.concatenate([_quiet_windows(r, cfg, cfg.precharge_bar) for r in res])
    med = float(np.median(est))
    print(f"\n[3] leak 43 L/h: {len(est)} quiet windows, median estimate={med:.1f} L/h ({100 * (med / 43 - 1):+.1f}%)")
    assert len(est) >= 10 and abs(med - 43.0) / 43.0 <= 0.15


def _slope(seg):
    return -np.polyfit(np.arange(len(seg)), seg, 1)[0]


def test_check_valve_signature():
    cfg = make_cfg()
    sc = DayScenario("check_valve", check_valve_burst_l=2.0, check_valve_seep_lph=10.0)
    res = simulate_building(cfg, [sc] * 20, seed=41)
    fast, slow = [], []
    for r in res:
        p = r.night_pressure_bar.astype(float)
        for i, off in enumerate(r.pump_off_s):
            t = int(off) - N0
            nxt = (r.pump_on_s[i + 1] - N0) if i + 1 < len(r.pump_on_s) else 10 ** 9
            if t < 5 or t + 125 > NIGHT_SAMPLES or nxt < t + 125:
                continue
            fast.append(_slope(p[t + 1:t + 16]))
            slow.append(_slope(p[t + 30:t + 121]))
    mf, ms = np.median(fast), np.median(slow)
    print(f"\n[4] check valve: n={len(fast)} drop rate 0-15s={mf:.4f} bar/s, 30-120s={ms:.5f} bar/s, ratio={mf / ms:.1f}")
    assert len(fast) >= 10 and mf >= 3 * ms


def test_tank_fault_short_cycling():
    cfg = make_cfg(cut_in=4.0, cut_out=5.5, pre=3.8, shutoff=7.5, has_pressure=False)
    day = slice(7 * 3600, 23 * 3600)

    def stats(sc, seed):
        res = simulate_building(cfg, [sc] * 12, seed=seed)
        starts, runs = [], []
        for r in res:
            m = (r.pump_on_s >= day.start) & (r.pump_on_s < day.stop)
            starts.append(m.sum() / 16.0)
            runs += list((r.pump_off_s - r.pump_on_s)[m])
        return np.mean(starts), np.mean(runs)

    s0, r0 = stats(DayScenario(), 51)
    s1, r1 = stats(DayScenario("tank_fault", precharge_bar_actual=0.5), 51)
    print(f"\n[5] daytime starts/h normal={s0:.1f} fault={s1:.1f} (x{s1 / s0:.1f}); mean run normal={r0:.0f}s fault={r1:.0f}s")
    assert s1 >= 3 * s0 and r1 < 0.6 * r0


def test_determinism_speed_and_shapes():
    rng = np.random.default_rng(7)
    cfg = random_building(rng, "B-DET")
    cfg.has_pressure = True
    sched = random_schedule(rng, cfg, 60)
    a = simulate_building(cfg, sched, seed=5)
    t = time.time()
    b = simulate_building(cfg, sched, seed=5)
    dt = time.time() - t
    for x, y in zip(a, b):
        assert np.array_equal(x.pump_on_s, y.pump_on_s) and np.array_equal(x.pump_off_s, y.pump_off_s)
        assert np.array_equal(x.night_pressure_bar, y.night_pressure_bar)
        assert x.night_pressure_bar.shape == (NIGHT_SAMPLES,) and x.night_pressure_bar.dtype == np.float32
        assert x.pump_on_s.dtype == np.int32 and len(x.pump_on_s) == len(x.pump_off_s)
        assert np.all(x.pump_off_s > x.pump_on_s) and (len(x.pump_on_s) < 2 or np.all(x.pump_on_s[1:] > x.pump_off_s[:-1]))
    print(f"\n[6] determinism OK; 60-day building (warm) = {dt:.2f} s")
    assert dt < 1.5
    cfg.has_pressure = False
    assert simulate_day(cfg, DayScenario(), 0, 0, np.random.default_rng(0)).night_pressure_bar is None


def test_random_schedule_mix():
    rng = np.random.default_rng(3)
    labels = []
    for i in range(300):
        cfg = random_building(rng, f"M{i}")
        s = random_schedule(rng, cfg, 60)
        labels.append({x.label for x in s} - {"normal"})
    frac_normal = np.mean([not l for l in labels])
    assert 0.3 < frac_normal < 0.5
