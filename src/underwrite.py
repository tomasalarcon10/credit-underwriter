"""The underwriting decision for one applicant: probability of default from the glass-box model, risk grade, decision
from expected value, and reasons. app/engine.js has the same functions; tests/parity_test.js compares them."""
from __future__ import annotations

import bisect
import math
from decimal import ROUND_HALF_UP, Decimal

import features as FT
import models as M

GRADES = [("A", 0.05), ("B", 0.10), ("C", 0.15), ("D", 0.20), ("E", 0.30), ("F", 0.40), ("G", 1.01)]
GAIN, LOSS, BAND = 0.12, 0.60, 0.025   # default economics: net gain on a repaid loan, loss given default, refer band around break-even
LABELS = {"income": "Annual income", "dti": "Debt-to-income ratio", "loan_amount": "Loan amount", "fico": "FICO score",
          "loan_to_income": "Loan size relative to income", "emp_years": "Years in current job", "purpose": "Loan purpose", "home": "Home ownership"}


def interp(x, xs, ys):
    """np.interp: linear interpolation, flat outside the range."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    i = bisect.bisect_right(xs, x)
    x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
    return y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def grade(pd_):
    return next(g for g, hi in GRADES if pd_ < hi)


def percentile(model, f, v):
    q = model["quantiles"].get(f)
    if q is None or v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return bisect.bisect_left(q, v) / (len(q) - 1)


def fx(v, d):
    """Fixed-point text rounded like JavaScript's toFixed (exact binary value, ties away from zero)."""
    return str(Decimal(v).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def fmt_value(f, v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "not reported"
    if f in ("income", "loan_amount"):
        return f"${int(fx(v, 0)):,}"
    if f == "dti":
        return fx(v, 1) + "%"
    if f == "loan_to_income":
        return fx(v * 100, 0) + "% of income"
    if f == "fico":
        return fx(v, 0)
    if f == "emp_years":
        return "10+ years" if v >= 10 else "under 1 year" if v == 0 else fx(v, 0) + " years"
    return str(v)


def assess(model, app, gain=GAIN, loss=LOSS, band=BAND):
    x = FT.one(app)
    xs = dict(zip(FT.FEATURES, x))
    raw = model["base"]
    contrib = {}
    for f in FT.FEATURES:
        v = M.shape_value(model["shapes"][f], xs[f])
        raw += v
        g = FT.GROUP[f]
        contrib[g] = contrib.get(g, 0.0) + v - model["means"][f]   # exact Shapley value of an additive model, in log-odds
    pd_ = interp(raw, model["calibration"]["x"], model["calibration"]["y"])
    breakeven = gain / (gain + loss)
    ev = (1 - pd_) * gain - pd_ * loss
    decision = "approve" if pd_ <= breakeven - band else "decline" if pd_ > breakeven + band else "refer"
    shown = {"purpose": app.get("purpose"), "home": app.get("home")}
    reasons = []
    for g, c in sorted(contrib.items(), key=lambda kv: (-kv[1], kv[0])):
        val = shown[g] if g in shown else xs[g]
        reasons.append({"factor": g, "label": LABELS[g], "value": fmt_value(g, val) if g not in shown else str(val).replace("_", " "),
                        "effect": c, "percentile": percentile(model, g, xs.get(g)) if g not in shown else None})
    return {"raw": raw, "pd": pd_, "grade": grade(pd_), "decision": decision, "expected_value": ev, "breakeven_pd": breakeven,
            "reasons": reasons, "adverse": [r for r in reasons if r["effect"] > 0][:4]}
