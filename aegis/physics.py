"""Pressure-tank physics (isothermal gas law). All inputs are gauge bar."""

from __future__ import annotations

import numpy as np

from .config import P_ATM_BAR


def to_abs(p_gauge_bar):
    return np.asarray(p_gauge_bar, dtype=float) + P_ATM_BAR


def tank_water_l(tank_volume_l: float, precharge_bar: float, p_bar):
    """Water held in the tank at gauge pressure p (0 if p <= pre-charge)."""
    p0 = to_abs(precharge_bar)
    p = to_abs(p_bar)
    return np.where(p > p0, tank_volume_l * (1.0 - p0 / p), 0.0)


def drawdown_volume_l(tank_volume_l: float, precharge_bar: float, cut_in_bar: float, cut_out_bar: float) -> float:
    """Water the tank delivers between cut-out and cut-in (one pump cycle).

    Example: 100 L, pre-charge 2.8, 3.0/4.5 bar  ->  ~25.9 L.
    """
    return float(tank_water_l(tank_volume_l, precharge_bar, cut_out_bar)
                 - tank_water_l(tank_volume_l, precharge_bar, cut_in_bar))


def leak_lph_from_starts(n_starts: float, drawdown_l: float, hours: float, legit_lph: float = 0.0) -> float:
    """Level 1 (on/off only): Q ≈ N × V_drawdown / T − Q_legit."""
    return max(0.0, n_starts * drawdown_l / hours - legit_lph)


def leak_lph_from_dpdt(tank_volume_l: float, precharge_bar: float, p_bar, dpdt_bar_per_s):
    """Level 2 (pressure, pump off): Q = P0_abs · V / P_abs² · |dP/dt|, returned in L/h."""
    p0 = to_abs(precharge_bar)
    p = to_abs(p_bar)
    return p0 * tank_volume_l / p**2 * np.abs(dpdt_bar_per_s) * 3600.0


def monthly_water_m3(leak_lph: float) -> float:
    return leak_lph * 24 * 30 / 1000.0


def monthly_cost_tl(leak_lph: float, price_tl_m3: float) -> float:
    return monthly_water_m3(leak_lph) * price_tl_m3
