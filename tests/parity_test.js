// Checks that app/engine.js reproduces src/underwrite.py on every case in outputs/parity_cases.json,
// then opens outputs/underwriter.html in Chromium and checks the page agrees with the engine.
const fs = require("fs"), path = require("path");
const root = path.resolve(__dirname, "..");
global.window = {};
eval(fs.readFileSync(path.join(root, "app/engine.js"), "utf8"));
const U = window.Underwriter;
const model = JSON.parse(fs.readFileSync(path.join(root, "outputs/model.json"), "utf8"));
const cases = JSON.parse(fs.readFileSync(path.join(root, "outputs/parity_cases.json"), "utf8"));
let worst = 0, n = 0, bad = 0;
const cmp = (a, b, what) => { n++; const d = Math.abs(a - b); if (d > worst) worst = d; if (!(d <= 1e-9)) { bad++; if (bad < 5) console.log("mismatch", what, a, b); } };
const same = (a, b, what) => { n++; if (a !== b) { bad++; if (bad < 5) console.log("mismatch", what, a, b); } };
for (const c of cases) {
  const r = U.assess(model, c.app, c.gain, c.loss, c.band);
  cmp(r.pd, c.pd, "pd"); cmp(r.raw, c.raw, "raw"); cmp(r.expected_value, c.ev, "ev");
  same(r.grade, c.grade, "grade"); same(r.decision, c.decision, "decision");
  c.reasons.forEach(([f, e, v, p], i) => {
    const x = r.reasons[i];
    same(x.factor, f, "factor"); cmp(x.effect, e, "effect"); same(x.value, v, "value");
    if (p === null) same(x.percentile, null, "pct"); else cmp(x.percentile, p, "pct");
  });
}
console.log(`engine parity: ${cases.length} cases, ${n} values, worst gap ${worst.toExponential(2)}, ${bad} mismatches`);
(async () => {
  const { chromium } = require("playwright");
  const b = await chromium.launch(process.env.BP ? { executablePath: process.env.BP } : {});
  const p = await b.newPage();
  const errs = []; p.on("pageerror", e => errs.push(String(e)));
  await p.route(/cdnjs/, r => r.fulfill({ path: "/tmp/plotly.min.js", contentType: "text/javascript" }));
  await p.goto("file://" + path.join(root, "outputs/underwriter.html"));
  await p.waitForTimeout(800);
  const ex = JSON.parse(await p.evaluate(() => JSON.stringify(DATA.examples)));
  let ui = 0;
  for (let i = 0; i < ex.length; i++) {
    await p.click(`#examples button[data-i="${i}"]`);
    const got = await p.evaluate(() => [document.getElementById("decision").textContent, document.getElementById("pdv").textContent]);
    const r = U.assess(model, ex[i]);
    if (got[0] !== r.decision || got[1] !== (r.pd * 100).toFixed(1) + "%") { ui++; console.log("ui mismatch", i, got, r.decision, r.pd); }
  }
  console.log(`browser: ${ex.length} examples, ${ui} mismatches, ${errs.length} page errors`);
  await b.close();
  const ok = bad === 0 && ui === 0 && errs.length === 0;
  console.log(ok ? "PASS" : "FAIL"); process.exit(ok ? 0 : 1);
})();
