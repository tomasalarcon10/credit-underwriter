"""Application features for the Lending Club data. The same transformation lives in app/engine.js (features())."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

PURPOSES = ["debt_consolidation", "credit_card", "home_improvement", "other", "major_purchase", "medical", "small_business", "car",
            "moving", "vacation", "house", "wedding", "renewable_energy", "educational"]
HOMES = ["MORTGAGE", "RENT", "OWN", "OTHER"]
NUMERIC = ["income", "dti", "loan_amount", "fico", "loan_to_income", "emp_years"]
FEATURES = NUMERIC + [f"purpose_{p}" for p in PURPOSES] + [f"home_{h}" for h in HOMES]
EMP = {"< 1 year": 0, "1 year": 1, "10+ years": 10, **{f"{k} years": k for k in range(2, 10)}}
GROUP = {**{f: f for f in NUMERIC}, **{f"purpose_{p}": "purpose" for p in PURPOSES}, **{f"home_{h}": "home" for h in HOMES}}
# Monotone constraints (+1: more of it can only raise predicted risk; -1: only lower it). Credit policy would insist on these.
MONOTONE = {"income": -1, "dti": 1, "loan_amount": 0, "fico": -1, "loan_to_income": 1, "emp_years": 0}


def emp_years(s):
    return EMP.get(s, float("nan"))


def frame(df):
    """Raw Lending Club columns -> model features (pandas, vectorised)."""
    out = pd.DataFrame(index=df.index)
    inc = df["revenue"].astype(float)
    out["income"] = inc.where(inc > 0)
    dti = df["dti_n"].astype(float)
    out["dti"] = dti.where((dti >= 0) & (dti < 100))         # 999 and negatives are data errors
    out["loan_amount"] = df["loan_amnt"].astype(float)
    out["fico"] = df["fico_n"].astype(float)
    out["loan_to_income"] = out["loan_amount"] / out["income"]
    out["emp_years"] = df["emp_length"].map(EMP).astype(float)
    for p in PURPOSES:
        out[f"purpose_{p}"] = (df["purpose"] == p).astype(float)
    for h in HOMES:
        out[f"home_{h}"] = (df["home_ownership_n"] == h).astype(float)
    return out[FEATURES]


def one(app):
    """A single application (dict with income, dti, loan_amount, fico, emp_length, purpose, home) -> feature list."""
    inc = float(app["income"]) if app.get("income") not in (None, "") else float("nan")
    inc = inc if inc > 0 else float("nan")
    dti = float(app["dti"]) if app.get("dti") not in (None, "") else float("nan")
    dti = dti if 0 <= dti < 100 else float("nan")
    amt = float(app["loan_amount"])
    x = {"income": inc, "dti": dti, "loan_amount": amt, "fico": float(app["fico"]),
         "loan_to_income": amt / inc if not math.isnan(inc) else float("nan"), "emp_years": emp_years(app.get("emp_length", "NI"))}
    for p in PURPOSES:
        x[f"purpose_{p}"] = 1.0 if app.get("purpose") == p else 0.0
    for h in HOMES:
        x[f"home_{h}"] = 1.0 if app.get("home") == h else 0.0
    return [x[f] for f in FEATURES]


def load(path):
    df = pd.read_csv(path, low_memory=False, usecols=["id", "issue_d", "revenue", "dti_n", "loan_amnt", "fico_n", "emp_length", "purpose",
                                                      "home_ownership_n", "addr_state", "zip_code", "Default"])
    df["issue"] = pd.to_datetime(df["issue_d"], format="%b-%Y")
    df["year"] = df["issue"].dt.year
    return df


def split(df):
    """Train on loans issued 2007-2014, validate and calibrate on 2015, test on 2016. Later vintages are left out: in this
    snapshot many 2017-2018 loans had not finished, and the finished ones over-represent early defaults and early payoffs."""
    return df[df["year"] <= 2014], df[df["year"] == 2015], df[df["year"] == 2016]
