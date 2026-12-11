// Twin of src/features.py (one), src/models.py (shape_value) and src/underwrite.py (assess).
(function (root) {
  const EMP = { "< 1 year": 0, "1 year": 1, "10+ years": 10 };
  for (let k = 2; k <= 9; k++) EMP[`${k} years`] = k;
  const NUMERIC = ["income", "dti", "loan_amount", "fico", "loan_to_income", "emp_years"];
  const LABELS = { income: "Annual income", dti: "Debt-to-income ratio", loan_amount: "Loan amount", fico: "FICO score",
    loan_to_income: "Loan size relative to income", emp_years: "Years in current job", purpose: "Loan purpose", home: "Home ownership" };
  const isNum = v => typeof v === "number" && !Number.isNaN(v);

  function bisectLeft(a, x) { let lo = 0, hi = a.length; while (lo < hi) { const m = (lo + hi) >> 1; if (a[m] < x) lo = m + 1; else hi = m; } return lo; }
  function bisectRight(a, x) { let lo = 0, hi = a.length; while (lo < hi) { const m = (lo + hi) >> 1; if (x < a[m]) hi = m; else lo = m + 1; } return lo; }

  function features(model, app) {
    let inc = app.income === null || app.income === undefined || app.income === "" ? NaN : Number(app.income);
    if (!(inc > 0)) inc = NaN;
    let dti = app.dti === null || app.dti === undefined || app.dti === "" ? NaN : Number(app.dti);
    if (!(dti >= 0 && dti < 100)) dti = NaN;
    const amt = Number(app.loan_amount);
    const x = { income: inc, dti, loan_amount: amt, fico: Number(app.fico), loan_to_income: isNum(inc) ? amt / inc : NaN,
      emp_years: (app.emp_length || "NI") in EMP ? EMP[app.emp_length] : NaN };
    for (const p of model.purposes) x[`purpose_${p}`] = app.purpose === p ? 1 : 0;
    for (const h of model.homes) x[`home_${h}`] = app.home === h ? 1 : 0;
    return x;
  }
  const group = f => (f.startsWith("purpose_") ? "purpose" : f.startsWith("home_") ? "home" : f);

  function shapeValue(sh, x) {
    if (!isNum(x)) return sh.missing;
    return sh.values[bisectLeft(sh.thresholds, x)];
  }
  function interp(x, xs, ys) {
    if (x <= xs[0]) return ys[0];
    if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
    const i = bisectRight(xs, x), x0 = xs[i - 1], x1 = xs[i], y0 = ys[i - 1], y1 = ys[i];
    return x1 === x0 ? y0 : y0 + (y1 - y0) * (x - x0) / (x1 - x0);
  }
  function grade(model, pd) { return model.grades.find(([g, hi]) => pd < hi)[0]; }
  function percentile(model, f, v) {
    const q = model.quantiles[f];
    if (!q || !isNum(v)) return null;
    return bisectLeft(q, v) / (q.length - 1);
  }
  function fmtValue(f, v) {
    if (!isNum(v)) return "not reported";
    const money = n => "$" + Math.round(n).toLocaleString("en-US");
    if (f === "income" || f === "loan_amount") return money(v);
    if (f === "dti") return v.toFixed(1) + "%";
    if (f === "loan_to_income") return (v * 100).toFixed(0) + "% of income";
    if (f === "fico") return v.toFixed(0);
    if (f === "emp_years") return v >= 10 ? "10+ years" : v === 0 ? "under 1 year" : v.toFixed(0) + " years";
    return String(v);
  }

  function assess(model, app, gain = model.gain, loss = model.loss, band = model.band) {
    const xs = features(model, app);
    let raw = model.base;
    const contrib = {};
    for (const f of model.features) {
      const v = shapeValue(model.shapes[f], xs[f]);
      raw += v;
      const g = group(f);
      contrib[g] = (contrib[g] || 0) + v - model.means[f];
    }
    const pd = interp(raw, model.calibration.x, model.calibration.y);
    const be = gain / (gain + loss), ev = (1 - pd) * gain - pd * loss;
    const decision = pd <= be - band ? "approve" : pd > be + band ? "decline" : "refer";
    const shown = { purpose: app.purpose, home: app.home };
    const reasons = Object.entries(contrib).sort((a, b) => (b[1] - a[1]) || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0)).map(([g, c]) => ({
      factor: g, label: LABELS[g], value: g in shown ? String(shown[g]).replace(/_/g, " ") : fmtValue(g, xs[g]), effect: c,
      percentile: g in shown ? null : percentile(model, g, xs[g]) }));
    return { raw, pd, grade: grade(model, pd), decision, expected_value: ev, breakeven_pd: be, reasons, adverse: reasons.filter(r => r.effect > 0).slice(0, 4) };
  }

  root.Underwriter = { features, shapeValue, interp, assess, LABELS, NUMERIC };
})(typeof window !== "undefined" ? window : globalThis);
