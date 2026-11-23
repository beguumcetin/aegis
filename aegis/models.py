"""Aegis models: normal detector (IsolationForest + per-building band), diagnosis classifier, flow regressor, alarm logic."""

from __future__ import annotations

import itertools
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from . import physics
from .config import FIXED_RULE_NIGHT_STARTS, LABELS, NIGHT_HOURS, SHADOW_DAYS
from .features import FEATURE_COLUMNS, Z_COLS, Z_COLS_NO_PRESSURE

warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', message='.*eval_set.*')
P_COLS = [f"p_{l}" for l in LABELS]
FLOW_EXTRA = ["phys_level1_lph", "phys_level2_lph"]
FLOW_COLUMNS = FEATURE_COLUMNS + FLOW_EXTRA
IF_Q_GRID = [0.95, 0.97, 0.98, 0.99, 0.995, 0.999]

DEFAULT_PARAMS = dict(
    if_quantile=0.99,      # which quantile of held-out normal nights maps to anomaly_score = 1
    cls_not_normal=0.5,    # mean P(not normal) over last 3 nights needed together with 2-of-3 anomalous nights
    cls_confident=0.9,     # classifier-only path: P(not normal) >= this on >=2 of the last 3 nights
    window=3, min_hits=2,
    single_night_p_leak=1.1,  # path 3: ONE anomalous night with P(leak) >= this raises an alarm (1.1 = off)
    extreme_duty=0.5,      # pump running >50% of 02-05: alarm even in shadow
)


# ----------------------------------------------------------------------------- training

def _xy(df, cols):
    return df[cols].astype(float)


def train_classifier(train: pd.DataFrame, val: pd.DataFrame, seed=0, small_leak_w=1.0):
    y = train["true_label"].map({l: i for i, l in enumerate(LABELS)}).to_numpy()
    yv = val["true_label"].map({l: i for i, l in enumerate(LABELS)}).to_numpy()
    clf = lgb.LGBMClassifier(objective="multiclass", num_class=len(LABELS), n_estimators=800, learning_rate=0.04,
                             num_leaves=15, min_child_samples=25, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.7, reg_lambda=2.0, random_state=seed, verbosity=-1, n_jobs=8)
    w = np.where((train['true_label'] == 'leak') & (train['true_leak_lph'] < 20), small_leak_w, 1.0)
    clf.fit(_xy(train, FEATURE_COLUMNS), y, sample_weight=w, eval_set=[(_xy(val, FEATURE_COLUMNS), yv)],
            callbacks=[lgb.early_stopping(50, verbose=False)])
    return clf


def add_physics_columns(df: pd.DataFrame, legit: dict) -> pd.DataFrame:
    """Level-1 (starts) and level-2 (gas law) physics estimates of leak flow, L/h."""
    out = df.copy()
    legit1 = legit["legit1_lph_per_apt"] * out["n_apartments"]
    legit2 = legit["legit2_lph_per_apt"] * out["n_apartments"]
    out["phys_level1_lph"] = np.maximum(
        0.0, out["night_starts"] * out["drawdown_l"] / NIGHT_HOURS - legit1)
    out["phys_level2_lph"] = np.where(out["q_gas_lph"].notna(), np.maximum(0.0, out["q_gas_lph"] - legit2), np.nan)
    return out


def physics_only_estimate(df_with_phys: pd.DataFrame) -> np.ndarray:
    return np.where(df_with_phys["phys_level2_lph"].notna(), df_with_phys["phys_level2_lph"],
                    df_with_phys["phys_level1_lph"])


def fit_legit_levels(train: pd.DataFrame) -> dict:
    """Typical legit night flow per apartment, measured on normal post-shadow nights of TRAIN buildings."""
    n = train[(train["true_label"] == "normal") & (train["day_index"] >= SHADOW_DAYS)]
    l1 = (n["night_starts"] * n["drawdown_l"] / NIGHT_HOURS / n["n_apartments"]).median()
    q = n["q_gas_lph"].dropna()
    l2 = (q / n.loc[q.index, "n_apartments"]).median()
    return dict(legit1_lph_per_apt=float(l1), legit2_lph_per_apt=float(l2 if not np.isnan(l2) else 0.0))


def train_flow(train, val, legit, seed=0):
    tr = add_physics_columns(train[train["true_label"] == "leak"], legit)
    va = add_physics_columns(val[val["true_label"] == "leak"], legit)
    reg = lgb.LGBMRegressor(objective="regression", n_estimators=1000, learning_rate=0.03, num_leaves=15,
                            min_child_samples=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                            reg_lambda=2.0, random_state=seed, verbosity=-1, n_jobs=8)
    reg.fit(_xy(tr, FLOW_COLUMNS), np.log1p(tr["true_leak_lph"]),
            eval_set=[(_xy(va, FLOW_COLUMNS), np.log1p(va["true_leak_lph"]))],
            callbacks=[lgb.early_stopping(50, verbose=False)])
    return reg


def _if_input(df, cols):
    return df[cols].astype(float).fillna(0.0).clip(-15, 15)


def fit_isolation(train: pd.DataFrame, seed=0):
    """IsolationForests on per-building-normalised features. Labels are used ONLY to choose which nights
    (true-normal, post-shadow) the forests are fitted on."""
    n = train[(train["true_label"] == "normal") & (train["day_index"] >= SHADOW_DAYS)]
    n2 = n[n["has_pressure"] == 1]
    mk = lambda: IsolationForest(n_estimators=300, max_samples=512, random_state=seed, n_jobs=8)
    return dict(l2=mk().fit(_if_input(n2, Z_COLS)), l1=mk().fit(_if_input(n, Z_COLS_NO_PRESSURE)))


def _if_raw_level(bundle, df, lvl):
    if lvl == "l2":
        return -bundle["iforest"]["l2"].score_samples(_if_input(df, Z_COLS))
    return -bundle["iforest"]["l1"].score_samples(_if_input(df, Z_COLS_NO_PRESSURE))


def if_raw_score(bundle, df: pd.DataFrame) -> np.ndarray:
    """Higher = more anomalous."""
    out = np.zeros(len(df))
    hp = (df["has_pressure"] == 1).to_numpy()
    if hp.any():
        out[hp] = -bundle["iforest"]["l2"].score_samples(_if_input(df[hp], Z_COLS))
    if (~hp).any():
        out[~hp] = -bundle["iforest"]["l1"].score_samples(_if_input(df[~hp], Z_COLS_NO_PRESSURE))
    return out


def _set_if_quantile(bundle, q):
    bundle["params"]["if_quantile"] = q
    cal = {}
    for lvl, raw in bundle["if_cal_raw"].items():
        med = float(np.median(raw))
        hi = float(np.quantile(raw, q))
        cal[lvl] = (med, max(hi - med, 1e-6))
    bundle["if_cal"] = cal


# ----------------------------------------------------------------------------- scoring

def base_predictions(bundle, feats: pd.DataFrame) -> pd.DataFrame:
    """Everything that does not depend on tunable alarm parameters."""
    df = feats.reset_index(drop=True).copy()
    proba = bundle["clf"].predict_proba(_xy(df, FEATURE_COLUMNS))
    for i, c in enumerate(P_COLS):
        df[c] = proba[:, i]
    df["p_abnormal"] = 1.0 - df["p_normal"]
    df["if_raw"] = if_raw_score(bundle, df)
    ph = add_physics_columns(df, bundle["legit"])
    df["phys_level1_lph"] = ph["phys_level1_lph"]
    df["phys_level2_lph"] = ph["phys_level2_lph"]
    df["leak_lph_model"] = np.maximum(0.0, np.expm1(bundle["reg"].predict(_xy(df, FLOW_COLUMNS))))
    df["leak_lph_physics"] = physics_only_estimate(df)
    df["rule_alarm"] = df["night_starts"] > FIXED_RULE_NIGHT_STARTS
    return df


def _roll_sum(x: np.ndarray, w: int) -> np.ndarray:
    c = np.cumsum(np.insert(x.astype(float), 0, 0.0))
    idx = np.arange(1, len(x) + 1)
    return c[idx] - c[np.maximum(idx - w, 0)]


def apply_alarm_logic(bundle, base: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    """Anomaly scores + alarm per building. Cheap, so it can be re-run while tuning thresholds on val."""
    P = dict(bundle["params"])
    if params:
        P.update(params)
    if params and "if_quantile" in params:
        _set_if_quantile(bundle, params["if_quantile"])
    df = base.copy()
    # IF score -> 0 (typical normal) .. 1 (quantile of held-out normal)
    sc = np.zeros(len(df))
    for lvl, mask in (("l2", df["has_pressure"] == 1), ("l1", df["has_pressure"] == 0)):
        med, span = bundle["if_cal"][lvl]
        m = mask.to_numpy()
        sc[m] = (df.loc[m, "if_raw"].to_numpy() - med) / span
    df["if_score"] = np.maximum(sc, 0.0)
    # night_starts vs the building's own band
    d = df["normal_high"] - df["base_starts_med"]
    df["starts_score"] = np.where(df["normal_high"].notna(),
                                  np.maximum(0.0, (df["night_starts"] - df["base_starts_med"]) / (d + 0.5)), 0.0)
    shadow = (df["day_index"] < SHADOW_DAYS).to_numpy()
    extreme = (df["night_duty"] > P["extreme_duty"]).to_numpy()
    score = np.maximum(df["if_score"], df["starts_score"]).to_numpy()
    score = np.where(shadow, np.minimum(score, 0.99), score)
    score = np.where(extreme, np.maximum(score, 1.5), score)
    df["anomaly_score"] = score
    df["is_anomalous_night"] = score >= 1.0
    alarm = np.zeros(len(df), dtype=bool)
    persist = np.zeros(len(df), dtype=int)
    w, k = P["window"], P["min_hits"]
    for _, g in df.groupby("building_id", sort=False):
        ix = g.index.to_numpy()
        a = g["is_anomalous_night"].to_numpy()
        pa = g["p_abnormal"].to_numpy()
        hits = _roll_sum(a, w)
        pmean = _roll_sum(pa, w) / np.minimum(np.arange(1, len(g) + 1), w)
        conf = _roll_sum(pa >= P["cls_confident"], w)
        cond = ((hits >= k) & (pmean >= P["cls_not_normal"])) | (conf >= k) | (a & (g["p_leak"].to_numpy() >= P["single_night_p_leak"]))
        sh = g["day_index"].to_numpy() < SHADOW_DAYS
        ex = g["night_duty"].to_numpy() > P["extreme_duty"]
        alarm[ix] = (cond & ~sh) | ex
        run = 0
        for j, v in enumerate(a):
            run = run + 1 if v else 0
            persist[ix[j]] = run
    df["alarm"] = alarm
    df["nights_persisting"] = persist
    # rule with persistence (fair comparison): >3 starts on >=2 of the last 3 nights
    rp = np.zeros(len(df), dtype=bool)
    for _, g in df.groupby("building_id", sort=False):
        rp[g.index.to_numpy()] = _roll_sum(g["rule_alarm"].to_numpy(), 3) >= 2
    df["rule_persistent"] = rp
    probs = df[P_COLS].to_numpy()
    df["diagnosis"] = np.array(LABELS)[probs.argmax(axis=1)]
    df["confidence"] = probs.max(axis=1)
    return df


def predict_table(bundle, feats: pd.DataFrame) -> pd.DataFrame:
    return apply_alarm_logic(bundle, base_predictions(bundle, feats))


# ----------------------------------------------------------------------------- evaluation helpers

def fault_episodes(labels: np.ndarray):
    """Maximal runs of non-normal label days -> list of (start, end_inclusive)."""
    eps, s = [], None
    for i, l in enumerate(labels):
        if l != "normal" and s is None:
            s = i
        if l == "normal" and s is not None:
            eps.append((s, i - 1))
            s = None
    if s is not None:
        eps.append((s, len(labels) - 1))
    return eps


def leak_bucket(lph: float) -> str:
    return "5-20" if lph < 20 else ("20-50" if lph < 50 else "50-200")


def detection_table(df: pd.DataFrame, alarm_col: str) -> pd.DataFrame:
    """One row per fault episode: building, label, mean leak, onset, delay in nights (1 = first faulty night), NaN if missed."""
    rows = []
    for bid, g in df.sort_values(["building_id", "day_index"]).groupby("building_id", sort=False):
        lab = g["true_label"].to_numpy()
        al = g[alarm_col].to_numpy()
        for s, e in fault_episodes(lab):
            hit = np.where(al[s:e + 1])[0]
            rows.append(dict(building_id=bid, label=lab[s], onset=s, length=e - s + 1,
                             leak_lph=float(g["true_leak_lph"].to_numpy()[s:e + 1].mean()),
                             delay=float(hit[0] + 1) if len(hit) else np.nan))
    return pd.DataFrame(rows, columns=["building_id", "label", "onset", "length", "leak_lph", "delay"])


def false_alarm_episodes(df: pd.DataFrame, alarm_col: str) -> int:
    """Alarm episodes (runs of consecutive alarm days) that start on a true-normal day."""
    n = 0
    for _, g in df.sort_values(["building_id", "day_index"]).groupby("building_id", sort=False):
        al = g[alarm_col].to_numpy()
        lab = g["true_label"].to_numpy()
        prev = False
        for a, l in zip(al, lab):
            if a and not prev and l == "normal":
                n += 1
            prev = a
    return n


def false_alarms_per_building_month(df, alarm_col):
    n_b = df["building_id"].nunique()
    n_days = df.groupby("building_id").size().mean()
    return false_alarm_episodes(df, alarm_col) / (n_b * n_days / 30.0)


def tuning_objective(df, alarm_col="alarm", miss_penalty=30.0):
    t = detection_table(df, alarm_col)
    d = t["delay"].fillna(miss_penalty)
    return float(d.mean()), false_alarms_per_building_month(df, alarm_col), float(t["delay"].notna().mean())


def tune_thresholds(bundle, val_feats: pd.DataFrame, max_fa=0.5, verbose=True):
    base = base_predictions(bundle, val_feats)
    grid = dict(if_quantile=[0.7, 0.75, 0.8, 0.85, 0.9, 0.95], cls_not_normal=[0.05, 0.1, 0.2, 0.3],
                cls_confident=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8], single_night_p_leak=[1.1, 0.9, 0.7, 0.5])
    best, results = None, []
    for q, a, b, c in itertools.product(*grid.values()):
        p = dict(if_quantile=q, cls_not_normal=a, cls_confident=b, single_night_p_leak=c)
        out = apply_alarm_logic(bundle, base, p)
        delay, fa, det = tuning_objective(out)
        results.append((p, delay, fa, det))
        if fa <= max_fa and (best is None or (delay, fa) < (best[1], best[2])):
            best = (p, delay, fa, det)
    if best is None:  # nothing satisfies the FA budget: take lowest FA
        best = min(results, key=lambda r: (r[2], r[1]))
    if verbose:
        print("tuned on val:", best)
    apply_alarm_logic(bundle, base, best[0])  # sets calibration for chosen quantile
    bundle["params"].update(best[0])
    bundle["tuning"] = dict(params=best[0], val_mean_delay_penalised=best[1], val_false_alarms_per_building_month=best[2],
                            val_detected_frac=best[3], max_fa=max_fa)
    return bundle


def train_all(train: pd.DataFrame, val: pd.DataFrame, seed=0, verbose=True, small_leak_w=1.0):
    legit = fit_legit_levels(train)
    bundle = dict(legit=legit, params=dict(DEFAULT_PARAMS), labels=LABELS, feature_columns=FEATURE_COLUMNS)
    bundle["clf"] = train_classifier(train, val, seed, small_leak_w)
    if verbose:
        print("classifier best iteration:", bundle["clf"].best_iteration_)
    bundle["reg"] = train_flow(train, val, legit, seed)
    bundle["iforest"] = fit_isolation(train, seed)
    n = val[(val["true_label"] == "normal") & (val["day_index"] >= SHADOW_DAYS)]
    cal = {}
    for lvl, m in (("l2", n["has_pressure"] == 1), ("l1", n["has_pressure"] == 0)):
        sub = n[m]
        if len(sub) < 200:
            sub = n
        cal[lvl] = _if_raw_level(bundle, sub, lvl)
    bundle["if_cal_raw"] = cal
    _set_if_quantile(bundle, bundle["params"]["if_quantile"])
    return tune_thresholds(bundle, val, verbose=verbose)
