"""Check the archived experiments offline. No model weights or raw input required."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import unquote, urlsplit
import zipfile

from bs4 import BeautifulSoup


ROOT = Path(__file__).resolve().parents[1]
ARCH = ROOT / "architecture"
RCA = ROOT / "rca"
ARCHIVE = ROOT / "archives" / "MR-TRACE诊断实验与复现.zip"
HTML = "MR-TRACE架构诊断.html"
ENV = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
           PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rows(name):
    with (ARCH/name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_archive():
    manifest = (ARCH/"SHA256SUMS.txt").read_bytes()
    assert sha(ARCHIVE.read_bytes()) == "9a340f338e78778ab74ca2ffe59d3ea96b2b8efc2eaa63bd5d7c08046ba37644"
    with zipfile.ZipFile(ARCHIVE) as z:
        assert z.testzip() is None and z.read("SHA256SUMS.txt") == manifest
        entries = dict(line.split("  ", 1)[::-1] for line in manifest.decode().splitlines())
        assert len(entries) == 131 and len(z.namelist()) == len(entries) + 1
        for name, expected in entries.items():
            assert (ARCH/name).resolve().is_relative_to(ARCH)
            assert sha(z.read(name)) == sha((ARCH/name).read_bytes()) == expected, name
    for name, count in [("results/records.zip", 1905), ("results/stress.zip", 1305),
                        ("pooling/inputs/blocks.zip", 300)]:
        with zipfile.ZipFile(RCA/name) as z:
            assert len(z.namelist()) == count and z.testzip() is None, name
    print("Verified architecture ZIP and 131 files, RCA windows, stress and pooling archives.")


def check_links():
    for html in (ARCH/HTML, RCA/"report.html"):
        page = BeautifulSoup(html.read_text(encoding="utf8"), "html.parser")
        for item in page.select("a[href]"):
            url = urlsplit(item["href"])
            if url.scheme in ("http", "https", "mailto"):
                continue
            if url.path:
                path = (html.parent/unquote(url.path)).resolve()
                assert path.is_relative_to(ROOT) and path.is_file(), item
            elif url.fragment:
                assert page.find(id=unquote(url.fragment)), item
    for folder in (ROOT/"docs", RCA, ARCH):
        docs = list(folder.rglob("*.md"))
        if folder == ROOT/"docs":
            docs.append(ROOT/"README.md")
        for doc in docs:
            for url in re.findall(r"\]\(([^)\s]+)\)", doc.read_text(encoding="utf8")):
                if "://" in url or url.startswith("#"):
                    continue
                path = (doc.parent/unquote(url.split("#")[0])).resolve()
                assert path.is_relative_to(ROOT) and path.exists(), (doc, url)
    print("Report anchors and local file links passed.")


def check_architecture():
    pop = rows("population.csv")
    keys = {r["file"] for r in pop}
    assert len(keys) == len(pop) == 180 and len({r["sha"] for r in pop}) == 164
    assert len({r["source"] for r in pop}) == 17
    streams = rows("cal/streams.csv")
    assert len(streams) == 1080
    assert {(r["file"],int(r["d"])) for r in streams} == {
        (name,d) for name in keys for d in [1,2,4,8,16,32]}
    assert {r["file"] for r in rows("unit/census.csv")} == keys
    score = {r["file"]:float(r["VUS-PR"]) for r in rows("cal/replayed.csv")}
    assert score.keys() == keys
    assert max(abs(score[r["file"]]-float(r["self"])) for r in pop) < 1e-10
    for col, method in [("max","base"), ("self","self")]:
        mean = 100*sum(float(r[col]) for r in pop)/len(pop)
        reported = next(r["mean"] for r in rows("cal/methods.csv") if r["method"]==method)
        assert abs(mean - float(reported)) < 1e-9
        print(f"{method} VUS-PR {mean:.4f}%")
    matrices = json.loads((ARCH/"sg/matrices.json").read_bytes())
    assert len(matrices) == 4
    for name,sample in matrices.items():
        for field in ("S","G","pi"):
            assert len(sample[field]) == 385, (name,field)
    assert len(rows("pairs.csv")) == 310 and len(rows("fixed.csv")) == 108
    print("180 entries, six rates, four interactive routing cases and ablation counts passed.")


def run(folder, *args):
    subprocess.run([sys.executable, "-B", *args], cwd=folder, env=ENV, check=True)


def rebuild_reports():
    # Renderers use working-directory paths. Isolate *all* writes from the archive.
    with tempfile.TemporaryDirectory(prefix="mrtrace-check-") as tmp:
        for folder, script, filename in [(ARCH, "build.py", HTML), (RCA, "src/render.py", "report.html")]:
            target = Path(tmp)/folder.name
            shutil.copytree(folder, target)
            run(target, script)
            def text(f):
                return f.read_text(encoding="utf-8")
            assert text(target/filename) == text(folder/filename), filename
            print("Restored", filename)


def main():
    if not __debug__:
        raise SystemExit("Run without -O to keep validation assertions enabled.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rebuild", action="store_true", help="rebuild both HTML files in a temporary directory")
    p.add_argument("--replay", action="store_true", help="recompute RCA rankings from frozen outputs")
    args = p.parse_args()
    check_archive()
    check_links()
    check_architecture()
    run(RCA, "pooling/checks.py")
    run(RCA, "reproduce.py", "replay" if args.replay else "check")
    if args.rebuild:
        rebuild_reports()
    print("All requested checks passed.")


if __name__ == "__main__":
    main()
