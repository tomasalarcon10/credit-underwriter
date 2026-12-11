"""README charts: PNG (kaleido) and interactive HTML."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import models as M
import underwrite as U

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "charts"
INK, MUTED, GRID = "#1F2430", "#5B6475", "#E3E7EE"
TEAL, ORANGE, RED, LIGHT = "#00798C", "#D9822B", "#B3412E", "#7FB8C2"
MODEL_NAMES = {"scorecard": "WoE scorecard", "gbm": "Full GBM", "glass_box": "Glass-box GBM", "fico_only": "FICO alone"}


def style(fig, title, subtitle=None, h=560, w=1000):
    t = f"<b>{title}</b>" + (f"<br><span style='font-size:13px;color:{MUTED}'>{subtitle}</span>" if subtitle else "")
    fig.update_layout(title=dict(text=t, x=0.01, xanchor="left", y=0.96), font=dict(family="Calibri, Carlito, Arial", size=14, color=INK),
                      paper_bgcolor="white", plot_bgcolor="white", height=h, width=w, margin=dict(l=70, r=30, t=100, b=60))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    return fig


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.write_html(OUT / f"{name}.html", include_plotlyjs="cdn")
    fig.write_image(OUT / f"{name}.png", scale=2)


def performance(m, name):
    t = m["models"]["test"]
    fig = make_subplots(1, 2, column_widths=[0.45, 0.55], subplot_titles=("Ranking power on 2016 loans", "Calibration of the glass box"))
    ks = ["fico_only", "scorecard", "glass_box", "gbm"]
    fig.add_bar(x=[MODEL_NAMES[k] for k in ks], y=[t[k]["auc"] for k in ks], marker_color=[GRID, LIGHT, TEAL, INK], text=[f"{t[k]['auc']:.3f}" for k in ks],
                textposition="outside", showlegend=False, row=1, col=1)
    d = m["stability"]["calibration_deciles"]
    mx = max(max(x["mean_pd"] for x in d), max(x["default_rate"] for x in d)) * 100 + 3
    fig.add_scatter(x=[0, mx], y=[0, mx], mode="lines", line=dict(color=MUTED, dash="dash"), showlegend=False, row=1, col=2)
    fig.add_scatter(x=[x["mean_pd"] * 100 for x in d], y=[x["default_rate"] * 100 for x in d], mode="lines+markers", marker=dict(size=9, color=TEAL),
                    line=dict(color=TEAL), name="Deciles of predicted PD", showlegend=False, row=1, col=2)
    fig.update_yaxes(range=[0.5, 0.7], title_text="AUC", row=1, col=1)
    fig.update_xaxes(title_text="Predicted probability of default (%)", row=1, col=2)
    fig.update_yaxes(title_text="Actual default rate (%)", row=1, col=2)
    style(fig, "How well the models separate and price risk",
          f"Trained on 2007-2014, calibrated on 2015, tested on 2016; 2016 defaults ran at {m['data']['default_rate']['test'] * 100:.1f}% vs "
          f"{m['data']['default_rate']['validation'] * 100:.1f}% in 2015, so actual defaults sit above the diagonal", h=480, w=1100)
    save(fig, name)


def economics(m, extra, name):
    cg, cf = extra["curves"]["glass_box"], extra["curves"]["fico_only"]
    e = m["economics"]
    fig = go.Figure()
    fig.add_scatter(x=[c["approval"] * 100 for c in cf], y=[c["return"] * 100 for c in cf], mode="lines", line=dict(color=MUTED, width=2), name="Rank by FICO alone")
    fig.add_scatter(x=[c["approval"] * 100 for c in cg], y=[c["return"] * 100 for c in cg], mode="lines", line=dict(color=TEAL, width=3), name="Rank by the glass-box model")
    fig.add_scatter(x=[e["approve"]["share"] * 100], y=[e["approve"]["return_per_dollar"] * 100], mode="markers", marker=dict(size=13, color=ORANGE),
                    name=f"Policy: approve when PD < {(e['breakeven_pd'] - e['band']) * 100:.1f}%")
    fig.add_hline(y=0, line=dict(color=INK, width=1))
    style(fig, "What the ranking is worth", f"Realised return per dollar lent on 2016 loans when approving the safest x%, assuming a {e['gain'] * 100:.0f}% gain "
          f"on a repaid loan and {e['loss'] * 100:.0f}% loss on a default", h=500)
    fig.update_xaxes(title="Share of applicants approved (%)")
    fig.update_yaxes(title="Return per dollar lent (%)")
    fig.update_layout(legend=dict(orientation="h", y=-0.15))
    save(fig, name)


def shapes(model, name):
    fs = ["fico", "dti", "loan_to_income", "income", "loan_amount", "emp_years"]
    fig = make_subplots(2, 3, subplot_titles=[U.LABELS[f] for f in fs], vertical_spacing=0.16, horizontal_spacing=0.07)
    for k, f in enumerate(fs):
        sh, q = model["shapes"][f], model["quantiles"][f]
        xs = np.linspace(q[1], q[99], 300)
        ys = [M.shape_value(sh, float(x)) - model["means"][f] for x in xs]
        r, c = k // 3 + 1, k % 3 + 1
        fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color=TEAL, width=3, shape="hv"), showlegend=False, row=r, col=c)
        fig.add_hline(y=0, line=dict(color=GRID), row=r, col=c)
    style(fig, "The glass-box model: one curve per factor", "Effect on the log-odds of default against the average borrower, 1st to 99th percentile; "
          "FICO, income, DTI and loan-to-income are constrained to be monotone", h=600, w=1100)
    save(fig, name)


def explanations(m, name):
    imp = m["explanations"]["importance"]
    order = sorted(imp, key=lambda g: imp[g]["gbm_mean_abs_shap"])
    fig = go.Figure()
    fig.add_bar(y=[U.LABELS[g] for g in order], x=[imp[g]["gbm_mean_abs_shap"] for g in order], orientation="h", name="Full GBM (TreeSHAP)", marker_color=INK)
    fig.add_bar(y=[U.LABELS[g] for g in order], x=[imp[g]["glass_box_mean_abs"] for g in order], orientation="h", name="Glass box (exact)", marker_color=TEAL)
    style(fig, "Do the two models give the same reasons?",
          f"Mean absolute contribution to log-odds on 50,000 test applicants; the top risk factor agrees for {m['explanations']['top_factor_agreement'] * 100:.0f}% of them", h=480)
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=-0.15))
    fig.update_xaxes(title="Mean |contribution| (log-odds)")
    save(fig, name)


def surface(extra, name):
    pd_, y, amt = extra["pd_test"], extra["yte"], extra["amt"]
    gains = np.linspace(0.04, 0.30, 27)
    losses = np.linspace(0.30, 1.0, 29)
    Z = np.zeros((len(losses), len(gains)))
    A = np.zeros_like(Z)
    for i, l in enumerate(losses):
        for j, g in enumerate(gains):
            ok = pd_ <= g / (g + l)
            prof = np.where(y[ok] == 1, -l, g) * amt[ok]
            Z[i, j] = prof.sum() / amt[ok].sum() * 100 if ok.any() else np.nan
            A[i, j] = ok.mean() * 100
    fig = go.Figure(go.Surface(x=gains * 100, y=losses * 100, z=Z, surfacecolor=A, colorscale=[[0, RED], [0.5, "#EDE6DD"], [1, TEAL]],
                               colorbar=dict(title="Approved (%)", len=0.6), hovertemplate="gain %{x:.0f}%<br>loss %{y:.0f}%<br>return %{z:.2f}%<extra></extra>"))
    style(fig, "Policy surface: the break-even rule under different economics",
          "Approve when PD < gain / (gain + loss); height = realised return per dollar on 2016 loans, colour = share approved", h=660)
    fig.update_layout(scene=dict(xaxis_title="Gain if repaid (%)", yaxis_title="Loss if default (%)", zaxis_title="Return per $ (%)",
                                 camera=dict(eye=dict(x=1.6, y=-1.6, z=0.9))), margin=dict(t=90, b=10))
    save(fig, name)


def grades(m, name):
    g = [x for x in m["grades"] if x["share"] > 0]
    fig = go.Figure()
    fig.add_bar(x=[x["grade"] for x in g], y=[x["mean_pd"] * 100 for x in g], name="Predicted PD", marker_color=LIGHT)
    fig.add_bar(x=[x["grade"] for x in g], y=[x["default_rate"] * 100 for x in g], name="Actual 2016 default rate", marker_color=TEAL)
    for x in g:
        fig.add_annotation(x=x["grade"], y=max(x["mean_pd"], x["default_rate"]) * 100, text=f"{x['share'] * 100:.0f}% of loans", showarrow=False,
                           yshift=14, font=dict(size=11, color=MUTED))
    style(fig, "Risk grades", "Grades are bands of calibrated PD; the label is each grade's share of 2016 applicants", h=460)
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=-0.15))
    fig.update_yaxes(title="%")
    save(fig, name)


def make(m, model, extra):
    performance(m, "model_performance")
    economics(m, extra, "lending_economics")
    shapes(model, "shape_functions")
    explanations(m, "explanations")
    surface(extra, "policy_surface_3d")
    grades(m, "risk_grades")
