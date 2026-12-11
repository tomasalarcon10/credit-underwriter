import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import features as FT  # noqa: E402
import models as M  # noqa: E402
import underwrite as U  # noqa: E402

OUT = ROOT / "outputs"
needs_outputs = pytest.mark.skipif(not (OUT / "model.json").exists(), reason="run src/report.py first")


def model():
    return json.loads((OUT / "model.json").read_text())


APP = {"income": 60000, "dti": 18.0, "loan_amount": 12000, "fico": 700, "emp_length": "5 years", "purpose": "credit_card", "home": "RENT"}


def test_one_matches_frame():
    df = pd.DataFrame([{"revenue": 60000, "dti_n": 18.0, "loan_amnt": 12000, "fico_n": 700, "emp_length": "5 years",
                        "purpose": "credit_card", "home_ownership_n": "RENT"}])
    a = FT.frame(df)[FT.FEATURES].to_numpy()[0]
    b = np.array(FT.one(APP))
    assert np.allclose(a, b, equal_nan=True)


def test_invalid_dti_and_missing_job_become_missing():
    x = dict(zip(FT.FEATURES, FT.one({**APP, "dti": 150, "emp_length": "NI"})))
    assert math.isnan(x["dti"]) and math.isnan(x["emp_years"])


def test_shape_functions_reproduce_lightgbm():
    rng = np.random.default_rng(0)
    n = 4000
    X = pd.DataFrame({f: rng.normal(size=n) for f in FT.FEATURES})
    X.loc[::7, "dti"] = np.nan
    y = (rng.random(n) < 1 / (1 + np.exp(-(X["fico"] - X["dti"].fillna(0))))).astype(int)
    booster = M.fit_gbm(X[:3000], y[:3000], X[3000:], y[3000:], additive=True)
    base, shapes = M.shape_functions(booster)
    ours = M.additive_raw(base, shapes, X)
    theirs = booster.predict(X, raw_score=True)
    assert np.max(np.abs(ours - theirs)) < 1e-9


@needs_outputs
def test_contributions_add_up_to_score():
    m = model()
    r = U.assess(m, APP)
    mean_raw = m["base"] + sum(m["means"].values())
    assert abs(sum(x["effect"] for x in r["reasons"]) - (r["raw"] - mean_raw)) < 1e-9


@needs_outputs
def test_monotone_in_fico_and_dti():
    m = model()
    pds = [U.assess(m, {**APP, "fico": f})["pd"] for f in range(640, 850, 10)]
    assert all(b <= a + 1e-12 for a, b in zip(pds, pds[1:]))
    pds = [U.assess(m, {**APP, "dti": d})["pd"] for d in range(0, 40, 2)]
    assert all(b >= a - 1e-12 for a, b in zip(pds, pds[1:]))


@needs_outputs
def test_decision_follows_break_even():
    m = model()
    for gain, loss in [(0.12, 0.6), (0.2, 0.5), (0.05, 0.9)]:
        r = U.assess(m, APP, gain, loss, 0.0)
        assert (r["decision"] == "approve") == (r["pd"] <= gain / (gain + loss))
        assert (r["expected_value"] >= 0) == (r["pd"] <= gain / (gain + loss) + 1e-12)


@needs_outputs
def test_adverse_reasons_raise_risk_and_are_sorted():
    r = U.assess(model(), {**APP, "fico": 662, "dti": 34, "loan_amount": 35000, "income": 40000})
    eff = [x["effect"] for x in r["adverse"]]
    assert eff and all(e > 0 for e in eff) and eff == sorted(eff, reverse=True)
    assert r["adverse"][0]["factor"] in ("fico", "loan_to_income", "dti")


@needs_outputs
def test_no_protected_or_geographic_inputs():
    m = model()
    banned = ("state", "zip", "addr", "sex", "age", "foreign", "personal")
    assert not any(b in f for f in m["shapes"] for b in banned)


@needs_outputs
def test_metrics_consistent():
    met = json.loads((OUT / "metrics.json").read_text())
    t = met["models"]["test"]
    assert t["glass_box"]["auc"] > t["fico_only"]["auc"] + 0.03
    assert abs(t["glass_box"]["auc"] - t["gbm"]["auc"]) < 0.01
    e = met["economics"]
    assert abs(e["approve"]["share"] + e["refer"]["share"] + e["decline"]["share"] - 1) < 1e-9
    assert e["approve"]["return_per_dollar"] > e["fico_rule_same_approval"]["return_per_dollar"]
    assert sum(g["share"] for g in met["grades"]) == pytest.approx(1)


def test_js_formatting_rounds_like_tofixed():
    assert U.fx(11.25, 1) == "11.3" and U.fx(0.5, 0) == "1" and U.fx(2.675, 2) == "2.67"
