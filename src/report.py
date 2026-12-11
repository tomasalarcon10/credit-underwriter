"""Train, validate and test the three models, run the decision economics and the German Credit check, and write
outputs/metrics.json, the glass-box model for the app, and the charts.

    python src/report.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).parent))
import features as FT  # noqa: E402
import models as M  # noqa: E402
import underwrite as U  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "outputs"


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def ks(y, s):
    order = np.argsort(s)
    y = np.asarray(y)[order]
    cb = np.cumsum(y) / y.sum()
    cg = np.cumsum(1 - y) / (1 - y).sum()
    return float(np.max(np.abs(cb - cg)))


def psi(a, b, bins=10):
    edges = np.quantile(a, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    pa = np.histogram(a, edges)[0] / len(a)
    pb = np.histogram(b, edges)[0] / len(b)
    pa, pb = np.clip(pa, 1e-6, None), np.clip(pb, 1e-6, None)
    return float(np.sum((pb - pa) * np.log(pb / pa)))


def evaluate(y, raw, pd_):
    return {"auc": roc_auc_score(y, raw), "gini": 2 * roc_auc_score(y, raw) - 1, "ks": ks(y, raw), "brier": brier_score_loss(y, pd_),
            "log_loss": log_loss(y, np.clip(pd_, 1e-6, 1 - 1e-6)), "mean_pd": float(np.mean(pd_)), "default_rate": float(np.mean(y))}


def economics(y, amt, pd_, gain, loss, band):
    """Realised result per dollar lent on the test loans if only approved loans had been made."""
    be = gain / (gain + loss)
    approve = pd_ <= be - band
    refer = (pd_ > be - band) & (pd_ <= be + band)
    profit = np.where(y == 1, -loss, gain) * amt
    def seg(m):
        return {"share": float(m.mean()), "default_rate": float(y[m].mean()) if m.any() else None,
                "return_per_dollar": float(profit[m].sum() / amt[m].sum()) if m.any() else None}
    return {"approve": seg(approve), "refer": seg(refer), "decline": seg(~approve & ~refer), "all": seg(np.ones_like(approve, bool)),
            "approve_or_refer": seg(approve | refer), "breakeven_pd": be}


def curve(y, amt, score, gain, loss, n=50):
    """Return per dollar and default rate when approving the best x% by a score (lower score = safer)."""
    order = np.argsort(score, kind="stable")
    y, amt = y[order], amt[order]
    prof = np.where(y == 1, -loss, gain) * amt
    cp, ca, cd = np.cumsum(prof), np.cumsum(amt), np.cumsum(y)
    out = []
    for q in np.linspace(0.02, 1.0, n):
        k = max(1, int(q * len(y)))
        out.append({"approval": float(q), "return": float(cp[k - 1] / ca[k - 1]), "default_rate": float(cd[k - 1] / k)})
    return out


def german():
    """German Credit: 5-fold CV of a logistic model and the glass-box GBM, with and without the protected attributes,
    and the expected cost under the dataset's own cost matrix (a bad loan approved costs 5, a good one declined costs 1)."""
    from scipy.io import arff
    data, meta = arff.loadarff(RAW / "german_credit.arff")
    df = pd.DataFrame(data)
    for c in df:
        if df[c].dtype == object:
            df[c] = df[c].str.decode("utf-8")
    y = (df.pop("class") == "bad").astype(int).to_numpy()
    protected = ["personal_status", "foreign_worker", "age"]
    res = {}
    for name, cols in (("all attributes", list(df.columns)), ("without sex, age and nationality", [c for c in df.columns if c not in protected])):
        X = pd.get_dummies(df[cols], dtype=float)
        aucs = {"logistic": [], "glass_box_gbm": []}
        costs = {"logistic": [], "glass_box_gbm": [], "approve_all": []}
        oof = {"logistic": np.zeros(len(y)), "glass_box_gbm": np.zeros(len(y))}
        for rep in range(5):
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(X, y):
                lr = LogisticRegression(C=0.3, max_iter=5000).fit((X.iloc[tr] - X.iloc[tr].mean()) / (X.iloc[tr].std() + 1e-9), y[tr])
                p_lr = lr.predict_proba((X.iloc[te] - X.iloc[tr].mean()) / (X.iloc[tr].std() + 1e-9))[:, 1]
                gb = lgb.train({"objective": "binary", "num_leaves": 2, "max_depth": 1, "learning_rate": 0.05, "min_data_in_leaf": 20,
                                "verbose": -1, "seed": rep}, lgb.Dataset(X.iloc[tr], y[tr]), num_boost_round=300)
                p_gb = gb.predict(X.iloc[te])
                for k, p in (("logistic", p_lr), ("glass_box_gbm", p_gb)):
                    aucs[k].append(roc_auc_score(y[te], p))
                    costs[k].append(float(np.mean(np.where(p > 1 / 6, np.where(y[te] == 0, 1, 0), np.where(y[te] == 1, 5, 0)))))
                    if rep == 0:
                        oof[k][te] = p
                costs["approve_all"].append(float(np.mean(np.where(y[te] == 1, 5, 0))))
        res[name] = {"auc": {k: float(np.mean(v)) for k, v in aucs.items()}, "auc_sd": {k: float(np.std(v)) for k, v in aucs.items()},
                     "cost_per_applicant": {k: float(np.mean(v)) for k, v in costs.items()}, "n_features": X.shape[1]}
    return {"n": int(len(y)), "bad_rate": float(y.mean()), "cost_threshold": 1 / 6, "results": res}


def run():
    df = FT.load(RAW / "lending_club.csv")
    tr, va, te = FT.split(df)
    Xtr, Xva, Xte = FT.frame(tr), FT.frame(va), FT.frame(te)
    ytr, yva, yte = tr["Default"].to_numpy(), va["Default"].to_numpy(), te["Default"].to_numpy()

    sc = M.fit_scorecard(Xtr, tr["Default"])
    gbm = M.fit_gbm(Xtr, ytr, Xva, yva)
    add = M.fit_gbm(Xtr, ytr, Xva, yva, additive=True)
    add = lgb.Booster(model_str=add.model_to_string(num_iteration=add.best_iteration))
    gbm_best = gbm.best_iteration
    base, shapes = M.shape_functions(add)

    raws = {"scorecard": (M.score_scorecard(sc, Xva), M.score_scorecard(sc, Xte)),
            "gbm": (gbm.predict(Xva, num_iteration=gbm_best, raw_score=True), gbm.predict(Xte, num_iteration=gbm_best, raw_score=True)),
            "glass_box": (M.additive_raw(base, shapes, Xva), M.additive_raw(base, shapes, Xte))}
    fico = (-Xva["fico"].to_numpy(), -Xte["fico"].to_numpy())
    cals = {k: M.calibrator(v[0], yva) for k, v in raws.items()}
    test = {k: evaluate(yte, v[1], M.calibrate(cals[k], v[1])) for k, v in raws.items()}
    test["fico_only"] = {"auc": roc_auc_score(yte, fico[1]), "gini": 2 * roc_auc_score(yte, fico[1]) - 1, "ks": ks(yte, fico[1])}
    valid = {k: roc_auc_score(yva, v[0]) for k, v in raws.items()}
    exported_gap = float(np.max(np.abs(raws["glass_box"][1] - add.predict(Xte, raw_score=True))))

    # geography: does adding the borrower's state help the full GBM?
    def with_state(d, X):
        Z = X.copy()
        Z["addr_state"] = d["addr_state"].astype("category")
        return Z
    Ztr, Zva, Zte = with_state(tr, Xtr), with_state(va, Xva), with_state(te, Xte)
    cats = Ztr["addr_state"].cat.categories
    for Z in (Zva, Zte):
        Z["addr_state"] = pd.Categorical(Z["addr_state"], categories=cats)
    gz = M.fit_gbm(Ztr, ytr, Zva, yva)
    geo_auc = roc_auc_score(yte, gz.predict(Zte, num_iteration=gz.best_iteration))

    pd_test = M.calibrate(cals["glass_box"], raws["glass_box"][1])
    pd_train = M.calibrate(cals["glass_box"], M.additive_raw(base, shapes, Xtr))
    amt = te["loan_amnt"].to_numpy(dtype=float)
    econ = economics(yte, amt, pd_test, U.GAIN, U.LOSS, U.BAND)
    k_app = econ["approve"]["share"]
    fico_cut = float(np.quantile(Xte["fico"], 1 - k_app))
    fico_rule = Xte["fico"].to_numpy() >= fico_cut
    prof = np.where(yte == 1, -U.LOSS, U.GAIN) * amt
    fico_same = {"fico_cutoff": fico_cut, "share": float(fico_rule.mean()), "default_rate": float(yte[fico_rule].mean()),
                 "return_per_dollar": float(prof[fico_rule].sum() / amt[fico_rule].sum())}
    curves = {"glass_box": curve(yte, amt, pd_test, U.GAIN, U.LOSS), "fico_only": curve(yte, amt, fico[1], U.GAIN, U.LOSS)}

    grades = []
    for g, hi in U.GRADES:
        lo = 0 if g == "A" else dict(U.GRADES)[chr(ord(g) - 1)]
        m = (pd_test >= lo) & (pd_test < hi)
        grades.append({"grade": g, "from": lo, "to": min(hi, 1.0), "share": float(m.mean()), "mean_pd": float(pd_test[m].mean()) if m.any() else None,
                       "default_rate": float(yte[m].mean()) if m.any() else None})
    deciles = []
    q = np.quantile(pd_test, np.linspace(0, 1, 11))
    for i in range(10):
        m = (pd_test >= q[i]) & (pd_test <= q[i + 1] if i == 9 else pd_test < q[i + 1])
        deciles.append({"mean_pd": float(pd_test[m].mean()), "default_rate": float(yte[m].mean()), "n": int(m.sum())})
    quarters = {str(p): float(roc_auc_score(yte[(te["issue"].dt.quarter == p).to_numpy()], raws["glass_box"][1][(te["issue"].dt.quarter == p).to_numpy()]))
                for p in (1, 2, 3, 4)}

    # explanations: full-GBM TreeSHAP vs the glass box's exact contributions, on 50,000 test applicants
    rng = np.random.default_rng(1)
    idx = rng.choice(len(Xte), 50000, replace=False)
    shap_g = gbm.predict(Xte.iloc[idx], num_iteration=gbm_best, pred_contrib=True)[:, :-1]
    means = {f: float(np.mean(M.additive_raw(0.0, {f: shapes[f]}, Xtr))) for f in FT.FEATURES}
    phi_a = np.column_stack([M.additive_raw(0.0, {f: shapes[f]}, Xte.iloc[idx]) - means[f] for f in FT.FEATURES])
    groups = sorted(set(FT.GROUP.values()))
    gi = {g: [j for j, f in enumerate(FT.FEATURES) if FT.GROUP[f] == g] for g in groups}
    G = np.column_stack([shap_g[:, gi[g]].sum(1) for g in groups])
    A = np.column_stack([phi_a[:, gi[g]].sum(1) for g in groups])
    importance = {g: {"gbm_mean_abs_shap": float(np.abs(G[:, k]).mean()), "glass_box_mean_abs": float(np.abs(A[:, k]).mean())} for k, g in enumerate(groups)}
    top_agree = float(np.mean(np.argmax(G, 1) == np.argmax(A, 1)))
    corr = {g: float(np.corrcoef(G[:, k], A[:, k])[0, 1]) for k, g in enumerate(groups)}

    model = {"base": base, "shapes": shapes, "calibration": cals["glass_box"], "means": means, "features": FT.FEATURES,
             "quantiles": {f: [float(v) for v in np.nanquantile(Xtr[f], np.linspace(0, 1, 101))] for f in FT.NUMERIC},
             "grades": U.GRADES, "gain": U.GAIN, "loss": U.LOSS, "band": U.BAND, "purposes": FT.PURPOSES, "homes": FT.HOMES,
             "test_pd_hist": np.histogram(pd_test, bins=np.linspace(0, 0.6, 61))[0].tolist()}
    sample = te.sample(2000, random_state=3)
    apps = [{"income": float(r.revenue), "dti": float(r.dti_n), "loan_amount": float(r.loan_amnt), "fico": float(r.fico_n), "emp_length": r.emp_length,
             "purpose": r.purpose, "home": r.home_ownership_n, "default": int(r.Default)} for r in sample.itertuples()]

    metrics = {"data": {"loans": int(len(df)), "train": int(len(tr)), "validation": int(len(va)), "test": int(len(te)),
                        "default_rate": {"train": float(ytr.mean()), "validation": float(yva.mean()), "test": float(yte.mean())},
                        "excluded_vintages": int((df["year"] >= 2017).sum())},
               "models": {"gbm_trees": int(gbm_best), "glass_box_stumps": int(add.num_trees()), "validation_auc": valid, "test": test,
                          "exported_glass_box_max_gap": exported_gap, "auc_with_state": geo_auc,
                          "auc_cost_of_glass_box": test["gbm"]["auc"] - test["glass_box"]["auc"]},
               "stability": {"psi_train_to_test": psi(pd_train, pd_test), "auc_by_quarter_2016": quarters, "calibration_deciles": deciles},
               "grades": grades, "economics": {"gain": U.GAIN, "loss": U.LOSS, "band": U.BAND, **econ, "fico_rule_same_approval": fico_same},
               "explanations": {"importance": importance, "top_factor_agreement": top_agree, "correlation_by_factor": corr, "sample": 50000},
               "german": german()}
    return metrics, model, apps, {"curves": curves, "pd_test": pd_test, "yte": yte, "Xte": Xte, "shapes": shapes, "means": means, "G": G, "A": A,
                                  "groups": groups, "amt": amt}


if __name__ == "__main__":
    metrics, model, apps, extra = run()
    OUT.mkdir(exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(clean(metrics), indent=1))
    (OUT / "model.json").write_text(json.dumps(clean(model), separators=(",", ":")))
    import build_app
    import charts
    import parity
    examples = parity.write(model, apps)
    build_app.build(clean(model), examples)
    charts.make(metrics, model, extra)
    print(json.dumps(clean(metrics["models"]["test"]), indent=1))
