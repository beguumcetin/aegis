"""Train classifier, flow regressor, isolation forests; tune alarm thresholds on val buildings."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json

import pandas as pd

from aegis import models
from aegis.config import ARTIFACTS_DIR, DATA_DIR
from aegis.pipeline import AegisModels


def main():
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    tr = pd.read_parquet(DATA_DIR / "features" / "train.parquet")
    va = pd.read_parquet(DATA_DIR / "features" / "val.parquet")
    bundle = models.train_all(tr, va, small_leak_w=3.0)
    AegisModels(bundle).save()
    info = dict(params=bundle["params"], legit=bundle["legit"], tuning=bundle["tuning"],
                clf_best_iteration=int(bundle["clf"].best_iteration_), reg_best_iteration=int(bundle["reg"].best_iteration_))
    (ARTIFACTS_DIR / "train_info.json").write_text(json.dumps(info, indent=2, default=float))
    print(json.dumps(info, indent=2, default=float))


if __name__ == "__main__":
    main()
