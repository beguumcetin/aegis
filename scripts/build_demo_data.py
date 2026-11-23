"""Build the 10 demo buildings with the REAL simulator + pipeline (scenarios chosen, outputs not hard-coded)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
from dataclasses import asdict

import numpy as np
import pandas as pd

from aegis.config import DEMO_DIR, DEMO_N_DAYS, DEMO_START_DATE
from aegis.pipeline import AegisModels, score_days
from aegis.simulator import pump_max_flow_for, simulate_building
from aegis.types import BuildingConfig, DayScenario

N = DEMO_N_DAYS


def sched(kind=None, start=0, end=N, **kw):
    s = [DayScenario() for _ in range(N)]
    for d in range(start, end):
        if kind == "leak":
            s[d] = DayScenario(label="leak", **kw)
        elif kind == "check_valve":
            s[d] = DayScenario(label="check_valve", **kw)
        elif kind == "tank_fault":
            k = d - start
            frac = min(1.0, (k + 1) / kw["decline"])
            s[d] = DayScenario(label="tank_fault", precharge_bar_actual=kw["pre0"] - (kw["pre0"] - kw["target"]) * frac)
    return s


def cfg(i, name, district, n_apt, tank, cin, cout, pressure=True):
    shutoff = round(cout + 1.4, 1)
    return BuildingConfig(building_id=f"B{i:02d}", n_apartments=n_apt, tank_volume_l=tank, cut_in_bar=cin, cut_out_bar=cout,
                          precharge_bar=round(cin - 0.2, 2), pump_max_flow_lph=round(pump_max_flow_for(n_apt, cin, cout, shutoff), 0),
                          pump_shutoff_bar=shutoff, has_pressure=pressure, water_price_tl_m3=59.9, name=name, district=district)


def main():
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    unusual = sched()
    for d in (18, 27, 36, 49):
        unusual[d].unusual_night_use = True
    spec = [
        (cfg(1, "Papatya Apartmanı", "Kadıköy", 32, 100, 3.0, 4.5), sched("leak", 56, leak_lph=40.0, leak_mode="continuous")),
        (cfg(2, "Lale Sitesi", "Çankaya", 24, 100, 3.0, 4.5), sched("check_valve", 40, check_valve_burst_l=2.0, check_valve_seep_lph=15.0)),
        (cfg(3, "Güneş Apartmanı", "Konak", 40, 150, 3.5, 5.0), sched("tank_fault", 45, decline=7, pre0=3.3, target=0.6)),
        (cfg(4, "Gül Apartmanı", "Nilüfer", 20, 80, 2.8, 4.3), sched("leak", 30, leak_lph=12.0, leak_mode="intermittent")),
        (cfg(5, "Çınar Sitesi", "Karşıyaka", 28, 100, 3.0, 4.5), sched("leak", 20, 30, leak_lph=120.0, leak_mode="continuous")),
        (cfg(6, "Menekşe Apartmanı", "Beşiktaş", 36, 120, 3.2, 4.7), unusual),
        (cfg(7, "Yıldız Residence", "Ataşehir", 64, 200, 3.5, 5.0), sched()),
        (cfg(8, "Zambak Apartmanı", "Maltepe", 16, 60, 2.8, 4.3), sched()),
        (cfg(9, "Akasya Sitesi", "Bornova", 48, 150, 3.2, 4.7), sched()),
        (cfg(10, "Nergis Apartmanı", "Mezitli", 24, 100, 3.0, 4.5, pressure=False), sched()),
    ]
    m = AegisModels.load()
    daily, events, press, cfgs = [], [], {}, []
    for k, (c, s) in enumerate(spec):
        days = simulate_building(c, s, seed=7000 + k, start_weekday=4)  # 2026-09-25 is a Friday
        df = score_days(m, c, days, DEMO_START_DATE)
        daily.append(df)
        cfgs.append(asdict(c))
        for d in days:
            events.append(pd.DataFrame(dict(building_id=c.building_id, day_index=d.day_index,
                                            on_s=d.pump_on_s.astype(np.int32), off_s=d.pump_off_s.astype(np.int32))))
            if d.night_pressure_bar is not None:
                press[f"{c.building_id}__{d.day_index}"] = d.night_pressure_bar.astype(np.float16)
    (DEMO_DIR / "buildings.json").write_text(json.dumps(cfgs, ensure_ascii=False, indent=1))
    D = pd.concat(daily, ignore_index=True)
    D.to_parquet(DEMO_DIR / "daily.parquet")
    pd.concat(events, ignore_index=True).to_parquet(DEMO_DIR / "pump_events.parquet")
    np.savez_compressed(DEMO_DIR / "night_pressure.npz", **press)
    for bid, g in D.groupby("building_id"):
        first = g[g["alarm"]]
        fa = g[g["alarm"] & (g["true_label"] == "normal")]
        print(bid, "first alarm day:", None if first.empty else int(first.day_index.iloc[0]),
              "| alarm days:", int(g["alarm"].sum()), "| false-alarm days:", len(fa),
              "| rule alarm days:", int(g["rule_alarm"].sum()),
              "| diag(alarm days):", g[g["alarm"]]["diagnosis"].value_counts().to_dict(),
              "| leak est (alarm leak days):", round(float(g[g["alarm"] & (g["diagnosis"] == "leak")]["leak_lph_est"].mean()), 1)
              if (g["alarm"] & (g["diagnosis"] == "leak")).any() else "")


if __name__ == "__main__":
    main()
