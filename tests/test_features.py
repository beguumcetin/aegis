import numpy as np

from aegis.features import FEATURE_COLUMNS, building_features, day_features
from tests.fakes import fake_building, fake_day, fake_days


def test_leak_night_features():
    cfg = fake_building()
    d = fake_day(cfg, 0, leak_lph=40.0)
    f = day_features(cfg, d)
    assert f["night_starts"] >= 3
    assert f["night_interval_cv"] < 0.2  # periodic
    assert abs(f["q_gas_lph"] - 40.0) / 40.0 < 0.25
    assert f["drop_linearity_r2"] > 0.9


def test_normal_night_low_starts():
    cfg = fake_building()
    f = day_features(cfg, fake_day(cfg, 0))
    assert f["night_starts"] <= 1


def test_check_valve_early_drop():
    cfg = fake_building()
    n = day_features(cfg, fake_day(cfg, 0, leak_lph=20.0))
    c = day_features(cfg, fake_day(cfg, 0, leak_lph=20.0, check_valve=True))
    assert c["early_drop_bar"] > n["early_drop_bar"] + 0.1


def test_no_pressure_gives_nan():
    cfg = fake_building(has_pressure=False)
    f = day_features(cfg, fake_day(cfg, 0, leak_lph=40.0))
    assert np.isnan(f["q_gas_lph"]) and f["has_pressure"] == 0 and f["night_starts"] >= 3


def test_nominal_precharge_only():
    cfg = fake_building()
    f = day_features(cfg, fake_day(cfg, 0))
    assert 20 < f["drawdown_l"] < 40


def test_history_uses_only_past_days():
    cfg = fake_building()
    days = fake_days(cfg, 30, leak_from=20)
    full = building_features(cfg, days)
    part = building_features(cfg, days[:18])
    cols = [c for c in full.columns if c not in ("true_label", "true_leak_lph")]
    a = full.loc[:17, cols].reset_index(drop=True)
    b = part[cols]
    assert np.allclose(a.select_dtypes("number").to_numpy(float), b.select_dtypes("number").to_numpy(float),
                       equal_nan=True)


def test_leak_onset_detected_by_history():
    cfg = fake_building()
    df = building_features(cfg, fake_days(cfg, 30, leak_from=20))
    assert df.loc[:19, "normal_high"].dropna().max() <= 3
    assert df.loc[20:, "night_starts"].min() > df.loc[20, "normal_high"]
    assert df.loc[22, "nights_over_band"] == 3
    assert df.loc[:13, "normal_high"].isna().all()
    assert set(FEATURE_COLUMNS) <= set(df.columns)
