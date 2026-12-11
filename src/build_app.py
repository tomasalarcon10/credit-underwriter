"""Inline the engine, the glass-box model and example applicants into one page: outputs/underwriter.html."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build(model, examples, out=ROOT / "outputs" / "underwriter.html"):
    html = (ROOT / "app" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "app" / "engine.js").read_text(encoding="utf-8")
    data = {"model": model, "examples": examples}
    html = html.replace("/*ENGINE_JS*/", js).replace("/*DATA*/null", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    out.write_text(html, encoding="utf-8")
    return out
