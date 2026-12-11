"""Download the two public credit datasets, on your own computer.

    python src/fetch.py

  * Lending Club granting-model dataset (Zenodo record 11295916, CC BY 4.0): 1.35 million Lending Club loans issued
    2007-2018 that ended fully paid or charged off, with only the variables known when the application was made
    (no interest rate or grade, which Lending Club set from its own risk model). About 170 MB.
  * German Credit (Statlog, UCI; OpenML dataset 31): 1,000 applicants with a 5:1 cost matrix, the classic benchmark.
Writes data/raw/lending_club.csv and data/raw/german_credit.arff.
"""
from __future__ import annotations

import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
FILES = {
    "lending_club.csv": ["https://zenodo.org/api/records/11295916/files/LC_loans_granting_model_dataset.csv/content",
                         "https://zenodo.org/records/11295916/files/LC_loans_granting_model_dataset.csv?download=1"],
    "german_credit.arff": ["https://www.openml.org/data/download/31/dataset_31_credit-g.arff"],
}
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"


def download(url, path):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
    tmp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        got, t0, last = 0, time.time(), 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            got += len(b)
            if time.time() - last > 2:
                last = time.time()
                pct = f"{100 * got / total:5.1f}%" if total else ""
                print(f"\r  {path.name}: {got / 1e6:7.1f} MB {pct}", end="", flush=True)
    tmp.replace(path)
    print(f"\r  {path.name}: {got / 1e6:7.1f} MB in {time.time() - t0:.0f}s        ")


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    for name, urls in FILES.items():
        p = RAW / name
        if p.exists() and p.stat().st_size > 1000:
            print(f"  {name}: already downloaded")
            continue
        ok = False
        for url in urls:
            for attempt in range(2):
                try:
                    download(url, p)
                    ok = True
                    break
                except Exception as e:
                    print(f"\n  {name}: {e} ({url[:60]}...)")
                    time.sleep(4)
            if ok:
                break
        if not ok:
            sys.exit(f"could not download {name}: open {urls[-1]} in a browser and save it as {p}")
    print("done")
