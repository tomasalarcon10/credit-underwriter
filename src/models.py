"""Three default models on the same features and split:
  * scorecard: logistic regression on weight-of-evidence bins (the bank-style points scorecard);
  * gbm: LightGBM with interactions (the accuracy benchmark);
  * additive: LightGBM restricted to one-split trees with monotone constraints, a glass-box model whose prediction is a sum
    of one curve per feature, so its explanations are exact.
"""
from __future__ import annotations

import bisect
import math

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

import features as FT

SEED = 7


# ---------------- weight-of-evidence scorecard ----------------
def woe_bins(x, y, n=10):
    """Quantile bins (missing values get their own bin) and their weight of evidence ln(%good / %bad)."""
    xs = x.dropna()
    edges = sorted(set(np.quantile(xs, np.linspace(0, 1, n + 1))[1:-1].tolist())) if xs.nunique() > n else sorted(xs.unique().tolist())[:-1]
    good, bad = (y == 0).sum(), (y == 1).sum()
    def bin_of(v):
        return -1 if pd.isna(v) else bisect.bisect_left(edges, v)
    b = x.map(bin_of)
    woe = {}
    for k, g in y.groupby(b):
        gd, bd = (g == 0).sum() + 0.5, (g == 1).sum() + 0.5
        woe[int(k)] = math.log((gd / good) / (bd / bad))
    return {"edges": edges, "woe": woe}


def woe_transform(X, bins):
    out = pd.DataFrame(index=X.index)
    for f, b in bins.items():
        idx = X[f].map(lambda v: -1 if pd.isna(v) else bisect.bisect_left(b["edges"], v))
        out[f] = idx.map(lambda k: b["woe"].get(int(k), 0.0))
    return out


def fit_scorecard(Xtr, ytr):
    bins = {f: woe_bins(Xtr[f], ytr) for f in FT.NUMERIC}
    W = woe_transform(Xtr, bins)
    W = pd.concat([W, Xtr[[c for c in FT.FEATURES if c not in FT.NUMERIC]]], axis=1)
    lr = LogisticRegression(C=1.0, max_iter=2000)
    lr.fit(W, ytr)
    return {"bins": bins, "model": lr, "columns": list(W.columns)}


def score_scorecard(sc, X):
    W = woe_transform(X, sc["bins"])
    W = pd.concat([W, X[[c for c in FT.FEATURES if c not in FT.NUMERIC]]], axis=1)[sc["columns"]]
    return sc["model"].decision_function(W)


# ---------------- LightGBM ----------------
def fit_gbm(Xtr, ytr, Xva, yva, additive=False):
    params = {"objective": "binary", "learning_rate": 0.05, "seed": SEED, "verbose": -1, "min_data_in_leaf": 200, "feature_fraction": 1.0,
              "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0}
    if additive:
        params.update({"num_leaves": 2, "max_depth": 1, "monotone_constraints": [FT.MONOTONE.get(f, 0) for f in FT.FEATURES],
                       "learning_rate": 0.1})
    else:
        params.update({"num_leaves": 63})
    dtr = lgb.Dataset(Xtr, ytr, free_raw_data=False)
    dva = lgb.Dataset(Xva, yva, reference=dtr)
    m = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    return m


# ---------------- glass-box export ----------------
def shape_functions(booster):
    """Turn an all-stump LightGBM model into one step function per feature: thresholds t_1 < ... < t_k, the value on each of
    the k+1 intervals (x <= t_1, t_1 < x <= t_2, ..., x > t_k) and the value when the feature is missing."""
    dump = booster.dump_model()
    names = dump["feature_names"]
    base = 0.0
    stumps = {f: [] for f in names}
    for t in dump["tree_info"]:
        s = t["tree_structure"]
        if "split_feature" not in s:
            base += s["leaf_value"]
            continue
        assert "split_feature" not in s["left_child"] and "split_feature" not in s["right_child"], "not a stump"
        stumps[names[s["split_feature"]]].append((float(s["threshold"]), s["left_child"]["leaf_value"], s["right_child"]["leaf_value"],
                                                  s["default_left"], s["missing_type"]))
    shapes = {}
    for f, st in stumps.items():
        th = sorted({x[0] for x in st})
        reps = [th[0] - 1.0] + [(a + b) / 2 for a, b in zip(th, th[1:])] + [th[-1] + 1.0] if th else [0.0]
        vals = [sum(l if r <= t else rr for t, l, rr, _, _ in st) for r in reps]

        def missing_value(st=st):
            v = 0.0
            for t, l, rr, dl, mt in st:
                if mt == "NaN":
                    v += l if dl else rr
                else:                       # missing treated as zero
                    v += l if 0.0 <= t else rr
            return v
        shapes[f] = {"thresholds": th, "values": vals, "missing": missing_value()}
    return base, shapes


def shape_value(sh, x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return sh["missing"]
    return sh["values"][bisect.bisect_left(sh["thresholds"], x)]


def additive_raw(base, shapes, X):
    """Raw (log-odds) score for each row of a DataFrame, from the exported step functions."""
    out = np.full(len(X), base)
    for f, sh in shapes.items():
        th, vals = np.array(sh["thresholds"]), np.array(sh["values"])
        v = X[f].to_numpy(dtype=float)
        idx = np.searchsorted(th, v, side="left")
        contrib = vals[np.clip(idx, 0, len(vals) - 1)] if len(th) else np.full(len(v), vals[0])
        contrib = np.where(np.isnan(v), sh["missing"], contrib)
        out += contrib
    return out


def calibrator(raw, y):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4)
    iso.fit(raw, y)
    return {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}


def calibrate(cal, raw):
    return np.interp(raw, cal["x"], cal["y"])
