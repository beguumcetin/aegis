"""Simulate train/val/test buildings and save feature tables (no raw arrays)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from aegis.config import DATA_DIR
from aegis.features import building_features
from aegis.simulator import random_building, random_schedule, simulate_building

SPLITS = {"train": (300, 1000), "val": (60, 2000), "test": (120, 3000)}
N_DAYS = 60


def one_building(prefix: str, i: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cfg = random_building(rng, f"{prefix}_{i:04d}")
    sched = random_schedule(rng, cfg, N_DAYS)
    days = simulate_building(cfg, sched, seed=seed, start_weekday=int(rng.integers(0, 7)))
    return building_features(cfg, days)


def main():
    out_dir = DATA_DIR / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, (n, base) in SPLITS.items():
        t = time.time()
        parts = Parallel(n_jobs=8)(delayed(one_building)(name, i, base + i) for i in range(n))
        df = pd.concat(parts, ignore_index=True)
        df.to_parquet(out_dir / f"{name}.parquet")
        print(f"{name}: {n} buildings, {len(df)} rows, {time.time() - t:.0f}s;",
              df["true_label"].value_counts(normalize=True).round(3).to_dict())


if __name__ == "__main__":
    main()
