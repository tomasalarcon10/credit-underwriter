"""Expected decisions for tests/parity_test.js: 2,000 test-year applicants scored by src/underwrite.py, under the default
economics and two alternative ones. Also picks a few example applicants for the app."""
from __future__ import annotations

import json
from pathlib import Path

import underwrite as U

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = [(U.GAIN, U.LOSS, U.BAND), (0.08, 0.70, 0.02), (0.20, 0.50, 0.03)]


def write(model, apps):
    from report import clean
    cases = []
    for a in apps:
        app = {k: v for k, v in a.items() if k != "default"}
        for g, l, b in SETTINGS:
            r = U.assess(model, app, g, l, b)
            cases.append({"app": app, "gain": g, "loss": l, "band": b, "pd": r["pd"], "raw": r["raw"], "grade": r["grade"], "decision": r["decision"],
                          "ev": r["expected_value"], "reasons": [[x["factor"], x["effect"], x["value"], x["percentile"]] for x in r["reasons"]]})
    (ROOT / "outputs" / "parity_cases.json").write_text(json.dumps(clean(cases)))
    scored = [(a, U.assess(model, {k: v for k, v in a.items() if k != "default"})) for a in apps]
    pick = []
    for want in ("approve", "refer", "decline"):
        c = [a for a, r in scored if r["decision"] == want and a["income"] > 20000 and 0 < a["dti"] < 60]
        pick += c[:2]
    return [{k: v for k, v in a.items() if k != "default"} for a in pick]
