"""Feature extraction: single-day features and per-building history features (past days only)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import physics
from .config import (DAY_END_H, DAY_START_H, NIGHT_END_H, NIGHT_HOURS, NIGHT_START_H, SHADOW_DAYS)
from .types import BuildingConfig, DayResult

N0 = NIGHT_START_H * 3600
N1 = NIGHT_END_H * 3600
D0 = DAY_START_H * 3600
D1 = DAY_END_H * 3600

# Fixed (not tuned) parameters of the per-building night_starts band
import os
BAND_K = float(os.environ.get("AEGIS_BAND_K", 2.5))
BAND_FLOOR = float(os.environ.get("AEGIS_BAND_FLOOR", 1.0))
HISTORY_DAYS = 14

BASE_COLS = [
    "night_starts", "night_run_s_mean", "night_run_s_std", "night_interval_mean_s", "night_interval_cv",
    "night_pumped_l_est", "night_duty",
    "drop_rate_bar_h", "early_drop_ratio", "early_drop_bar", "drop_linearity_r2", "q_gas_lph",
    "min_night_pressure_bar",
    "day_starts_per_hour", "day_run_s_mean", "day_run_s_min", "short_cycle_count",
    "weekday", "is_weekend", "n_apartments", "tank_volume_l", "drawdown_l", "starts_per_apartment",
    "has_pressure",
]
# features normalised against the building's own shadow baseline (robust z-score)
Z_FEATURES = [
    "night_starts", "night_run_s_mean", "night_interval_cv", "night_pumped_l_est",
    "drop_rate_bar_h", "early_drop_ratio", "early_drop_bar", "drop_linearity_r2", "q_gas_lph",
    "min_night_pressure_bar", "day_starts_per_hour", "day_run_s_mean", "short_cycle_count",
]
PRESSURE_Z_FEATURES = ["drop_rate_bar_h", "early_drop_ratio", "early_drop_bar", "drop_linearity_r2",
                       "q_gas_lph", "min_night_pressure_bar"]
Z_COLS = [f"{f}_z" for f in Z_FEATURES]
Z_COLS_NO_PRESSURE = [f"{f}_z" for f in Z_FEATURES if f not in PRESSURE_Z_FEATURES]
HIST_COLS = ["night_starts_dev", "q_gas_dev", "nights_over_band"]
FEATURE_COLUMNS = BASE_COLS + HIST_COLS + Z_COLS
META_COLS = ["building_id", "day_index", "true_label", "true_leak_lph", "unusual_night_use"]
BAND_COLS = ["normal_low", "normal_high", "base_starts_med"]

# absolute floors for the z-score scale (units of each feature)
Z_ABS_FLOOR = {
    "night_starts": 1.0, "night_run_s_mean": 2.0, "night_interval_cv": 0.1, "night_pumped_l_est": 10.0,
    "drop_rate_bar_h": 0.05, "early_drop_ratio": 0.3, "early_drop_bar": 0.003, "drop_linearity_r2": 0.1,
    "q_gas_lph": 2.0, "min_night_pressure_bar": 0.1, "day_starts_per_hour": 0.3, "day_run_s_mean": 2.0,
    "short_cycle_count": 1.0,
}


def _fit_line(y: np.ndarray):
    """Least-squares line on a 1 Hz segment -> (slope per second, r2, mean)."""
    n = len(y)
    x = np.arange(n, dtype=float)
    xm = x.mean()
    ym = float(y.mean())
    sxx = float(((x - xm) ** 2).sum())
    sxy = float(((x - xm) * (y - ym)).sum())
    syy = float(((y - ym) ** 2).sum())
    slope = sxy / sxx
    r2 = 1.0 if syy < 1e-12 else (sxy * sxy) / (sxx * syy)
    return slope, r2, ym


def _pressure_features(cfg: BuildingConfig, p: np.ndarray, on: np.ndarray, off: np.ndarray) -> dict:
    out = dict(drop_rate_bar_h=np.nan, early_drop_ratio=np.nan, early_drop_bar=np.nan,
               drop_linearity_r2=np.nan, q_gas_lph=np.nan, min_night_pressure_bar=np.nan)
    p = np.asarray(p, dtype=float)
    out["min_night_pressure_bar"] = float(np.nanmin(p))
    n = len(p)
    on_n = on[(on >= N0) & (on < N1)]
    off_n = off[(off >= N0) & (off < N1)]
    # (start index, end index, is_real_stop)
    periods = []
    running_at_start = bool(np.any((on < N0) & (off > N0)))
    if not running_at_start:
        end = int(on_n[0]) if len(on_n) else N1
        periods.append((0, min(end, N1) - N0, False))
    for t0 in off_n:
        nxt = on[on > t0]
        end = int(nxt[0]) if len(nxt) else N1
        periods.append((int(t0) - N0, min(end, N1) - N0, True))
    rates, r2s, qs, early_bar, early_ratio = [], [], [], [], []
    for a, b, real in periods:
        b = min(b, n)
        if b - a < 90:
            continue
        seg = p[a + 30:b]
        if np.isnan(seg).any():
            continue
        slope, r2, pm = _fit_line(seg)
        drop = max(-slope, 0.0)  # bar/s, positive when falling
        rates.append(drop * 3600.0)
        r2s.append(r2)
        qs.append(float(physics.leak_lph_from_dpdt(cfg.tank_volume_l, cfg.precharge_bar, pm, drop)))
        if real and b - a >= 120:
            s15, _, _ = _fit_line(p[a:a + 15])
            late, _, _ = _fit_line(p[a + 30:a + 120])
            early_bar.append(max(p[a] - p[a + 15], 0.0))
            early_ratio.append(float(np.clip(max(-s15, 0.0) / max(-late, 2e-4), 0.0, 50.0)))
    if rates:
        out["drop_rate_bar_h"] = float(np.median(rates))
        out["drop_linearity_r2"] = float(np.median(r2s))
        out["q_gas_lph"] = float(np.median(qs))
    if early_bar:
        out["early_drop_bar"] = float(np.median(early_bar))
        out["early_drop_ratio"] = float(np.median(early_ratio))
    return out


def day_features(cfg: BuildingConfig, day: DayResult) -> dict:
    """Features of one day, no history. Uses the NOMINAL pre-charge only."""
    on = np.asarray(day.pump_on_s, dtype=float)
    off = np.asarray(day.pump_off_s, dtype=float)
    drawdown = physics.drawdown_volume_l(cfg.tank_volume_l, cfg.precharge_bar, cfg.cut_in_bar, cfg.cut_out_bar)
    f: dict = {}
    m = (on >= N0) & (on < N1)
    on_n, off_n = on[m], off[m]
    runs = off_n - on_n
    f["night_starts"] = int(m.sum())
    f["night_run_s_mean"] = float(runs.mean()) if len(runs) else np.nan
    f["night_run_s_std"] = float(runs.std()) if len(runs) > 1 else np.nan
    iv = np.diff(on_n)
    f["night_interval_mean_s"] = float(iv.mean()) if len(iv) else np.nan
    f["night_interval_cv"] = float(iv.std() / iv.mean()) if len(iv) >= 2 and iv.mean() > 0 else np.nan
    f["night_pumped_l_est"] = float(f["night_starts"] * drawdown)
    overlap = np.clip(np.minimum(off, N1) - np.maximum(on, N0), 0, None)
    f["night_duty"] = float(overlap.sum() / (N1 - N0))
    if day.night_pressure_bar is not None and cfg.has_pressure:
        f.update(_pressure_features(cfg, day.night_pressure_bar, on, off))
    else:
        f.update(dict(drop_rate_bar_h=np.nan, early_drop_ratio=np.nan, early_drop_bar=np.nan,
                      drop_linearity_r2=np.nan, q_gas_lph=np.nan, min_night_pressure_bar=np.nan))
    md = (on >= D0) & (on < D1)
    druns = (off - on)[md]
    f["day_starts_per_hour"] = float(md.sum() / ((D1 - D0) / 3600))
    f["day_run_s_mean"] = float(druns.mean()) if len(druns) else np.nan
    f["day_run_s_min"] = float(druns.min()) if len(druns) else np.nan
    f["short_cycle_count"] = int((druns < 15).sum())
    f["weekday"] = int(day.weekday)
    f["is_weekend"] = int(day.weekday >= 5)
    f["n_apartments"] = cfg.n_apartments
    f["tank_volume_l"] = cfg.tank_volume_l
    f["drawdown_l"] = drawdown
    f["starts_per_apartment"] = float(len(on) / cfg.n_apartments)
    f["has_pressure"] = int(cfg.has_pressure)
    return f


def baseline_band(starts_prior: np.ndarray):
    """(median, sigma, low, high) of night_starts from baseline days; high is an integer (outside = starts > high)."""
    v = np.asarray(starts_prior, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 3:
        return np.nan, np.nan, np.nan, np.nan
    med = float(np.median(v))
    sig = 1.4826 * float(np.median(np.abs(v - med)))
    delta = max(BAND_K * sig, BAND_FLOOR)
    return med, sig, float(max(0.0, np.floor(med - delta))), float(np.floor(med + delta))


def _robust_stats(vals: np.ndarray, feat: str):
    v = vals[~np.isnan(vals)]
    if len(v) < 3:
        return np.nan, np.nan
    med = float(np.median(v))
    mad = 1.4826 * float(np.median(np.abs(v - med)))
    return med, max(mad, 0.15 * abs(med), Z_ABS_FLOOR[feat])


def building_features(cfg: BuildingConfig, days: list[DayResult]) -> pd.DataFrame:
    """One row per day. History features use ONLY days before the current one."""
    rows = [day_features(cfg, d) for d in days]
    df = pd.DataFrame(rows)
    n = len(df)
    df.insert(0, "building_id", cfg.building_id)
    df.insert(1, "day_index", [d.day_index for d in days])
    df["true_label"] = [d.true_label for d in days]
    df["true_leak_lph"] = [d.true_leak_lph for d in days]
    df["unusual_night_use"] = [bool(d.scenario.unusual_night_use) for d in days]

    cols = {f: df[f].to_numpy(dtype=float) for f in Z_FEATURES}
    starts = cols["night_starts"]
    q = cols["q_gas_lph"]
    z = {f: np.full(n, np.nan) for f in Z_FEATURES}
    low = np.full(n, np.nan)
    high = np.full(n, np.nan)
    med_s = np.full(n, np.nan)
    over = np.zeros(n, dtype=bool)
    persist = np.zeros(n, dtype=int)
    dev_s = np.full(n, np.nan)
    dev_q = np.full(n, np.nan)
    cache: dict[int, tuple] = {}
    for i in range(n):
        j = min(i, SHADOW_DAYS)  # baseline = days [0, j): expanding in shadow, fixed shadow window after
        if j not in cache:
            stats = {f: _robust_stats(cols[f][:j], f) for f in Z_FEATURES}
            cache[j] = (stats, baseline_band(starts[:j]))
        stats, (bm, _, bl, bh) = cache[j]
        for f in Z_FEATURES:
            med, sc = stats[f]
            if not np.isnan(med) and not np.isnan(cols[f][i]):
                z[f][i] = (cols[f][i] - med) / sc
        if i >= SHADOW_DAYS:
            low[i], high[i], med_s[i] = bl, bh, bm
            over[i] = starts[i] > bh
        persist[i] = (persist[i - 1] + 1 if i > 0 else 1) if over[i] else 0
        # rolling median of previous <=14 days, preferring days not over the band
        lo = max(0, i - HISTORY_DAYS)
        idx = np.arange(lo, i)
        if len(idx) >= 3:
            keep = idx[~over[idx]]
            use = keep if len(keep) >= 5 else idx
            dev_s[i] = starts[i] - np.median(starts[use])
            qv = q[use]
            qv = qv[~np.isnan(qv)]
            if len(qv) >= 3 and not np.isnan(q[i]):
                dev_q[i] = q[i] - np.median(qv)
    for f in Z_FEATURES:
        df[f"{f}_z"] = z[f]
    df["night_starts_dev"] = dev_s
    df["q_gas_dev"] = dev_q
    df["nights_over_band"] = persist
    df["normal_low"] = low
    df["normal_high"] = high
    df["base_starts_med"] = med_s
    return df
