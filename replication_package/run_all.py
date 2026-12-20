"""Reproduce every number, table and figure of the paper from the data and the saved results, and compile the paper.

    python run_all.py                 run every step, compare each output with the copy in this package, compile manuscript/
    python run_all.py --no-latex      the same without compiling
    python run_all.py --latex-only    compile manuscript/ as it is

Steps (about two minutes): raw files against their SHA-256; survey panels and regressions; the survey statements of the text; typed
inputs from public workbooks; the seven-country calculation and the industry test; the demography and the generated files that the
manuscript reads (manuscript/generated/), from results/. Every output file is compared with the copy shipped here: text exactly (line
endings and a byte-order mark aside), numbers in CSV and JSON files to a relative tolerance of 1e-9. The manuscript is compiled three
times in build/ and checked for errors, undefined references and "??". Nothing is written outside this folder and nothing is downloaded.
The computations behind results/ take several hours; they are in solve/ and model/ (python run_solve.py).
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV = dict(PYTHONHASHSEED="0", PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", PYTHONWARNINGS="ignore",
           OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", SOURCE_DATE_EPOCH="946684800")
STEPS = [
    ("raw files match their recorded SHA-256 (data/raw/MANIFEST.md)", ["survey/check_raw.py"], None),
    ("survey panels from the MHLW workbooks", ["survey/build_panel.py"], None),
    ("industry-panel regressions and survey series", ["survey/industry_regressions.py"], "data/industry_regressions_output.txt"),
    ("experienced workers per entrant", ["survey/experienced_per_entrant.py"], None),
    ("shortfalls at two dates", ["survey/two_date_shortfall.py"], None),
    ("JILPT survey by firm size against the table in the manuscript", ["survey/jilpt_by_size.py"], "output/survey/jilpt_by_size.txt"),
    ("inputs typed from public workbooks", ["survey/extract_sources.py"], None),
    ("teaching pressure in seven countries", ["evidence/code/countries_pressure.py"], None),
    ("seven countries: alternative assumptions", ["evidence/code/countries_sensitivity.py"], None),
    ("the industry test", ["evidence/code/industry_run.py"], None),
    ("demography and the generated files of the manuscript", ["report/make_generated.py"], None),
]
WATCH = ["data", "output", "evidence/out", "manuscript/generated", "data/sources"]
SKIP = re.compile(r"(^|/)(raw|mhlw|sb)(/|$)|\.(xlsx|xls|pdf|png)$")
TEXT = {".tex", ".txt", ".md", ".py"}


def files():
    out = {}
    for w in WATCH:
        for p in sorted((HERE / w).rglob("*")):
            rel = p.relative_to(HERE).as_posix()
            if p.is_file() and not SKIP.search(rel):
                out[rel] = p.read_bytes()
    return out


def _num(s):
    try:
        return float(s)
    except ValueError:
        return None


def close(a, b):
    x, y = _num(a), _num(b)
    if x is None or y is None:
        return a == b
    if math.isnan(x) or math.isnan(y):
        return math.isnan(x) and math.isnan(y)
    return math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12)


def jclose(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(jclose(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(jclose(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return close(str(a), str(b))
    return a == b


def same(rel, a, b):
    if a == b:
        return True
    if a is None or b is None:
        return False
    ta = a.decode("utf-8-sig", "replace").replace("\r\n", "\n")
    tb = b.decode("utf-8-sig", "replace").replace("\r\n", "\n")
    if ta == tb:
        return True
    if rel.endswith(".csv"):
        ra, rb = list(csv.reader(io.StringIO(ta))), list(csv.reader(io.StringIO(tb)))
        return len(ra) == len(rb) and all(len(x) == len(y) and all(close(u, v) for u, v in zip(x, y)) for x, y in zip(ra, rb))
    if rel.endswith(".json"):
        try:
            return jclose(json.loads(ta), json.loads(tb))
        except ValueError:
            return False
    return False


def compile_manuscript():
    build = HERE / "build"
    shutil.rmtree(build, ignore_errors=True)
    shutil.copytree(HERE / "manuscript", build)
    for _ in range(3):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "WhoWillTeach.tex"], cwd=build, capture_output=True)
    log = (build / "WhoWillTeach.log").read_text(encoding="utf-8", errors="replace")
    bad = [l for l in log.splitlines() if l.startswith("!") or re.search(r"(Reference|Citation) .* undefined", l) or "Rerun to get" in l]
    pages = re.search(r"Output written on .*?\((\d+) pages", log, re.S)
    qq = None
    try:
        import pymupdf
        with pymupdf.open(build / "WhoWillTeach.pdf") as doc:
            qq = sum(p.get_text().count("??") for p in doc)
    except Exception:
        pass
    print(f"LaTeX: exit {r.returncode}; build/WhoWillTeach.pdf, {pages.group(1) + ' pages' if pages else 'no PDF'}"
          + ("" if qq is None else f"; '??' in the text: {qq}"))
    for l in bad:
        print("  " + l)
    return not (r.returncode or bad or not pages or qq)


def main():
    if "--latex-only" in sys.argv:
        return 0 if compile_manuscript() else 1
    produce = "--produce" in sys.argv
    (HERE / "output" / "survey").mkdir(parents=True, exist_ok=True)
    before = files()
    env = dict(os.environ, **ENV)
    failed = []
    for desc, args, capture in STEPS:
        t0 = time.time()
        print(f"--> {desc}\n    python {' '.join(args)}", flush=True)
        r = subprocess.run([sys.executable, *args], cwd=HERE, env=env, capture_output=True)
        if capture and r.returncode == 0:
            (HERE / capture).write_bytes(r.stdout.replace(b"\r\n", b"\n"))
        if r.returncode:
            failed.append(args[0])
            print(f"    FAILED (exit {r.returncode})\n" + (r.stdout + r.stderr).decode("utf-8", "replace")[-2000:], flush=True)
        else:
            print(f"    ok, {time.time() - t0:.0f}s", flush=True)
    if produce:
        return 1 if failed else 0
    after = files()
    names = sorted(set(before) | set(after))
    differ = [n for n in names if not same(n, before.get(n), after.get(n))]
    print(f"\n{len(names) - len(differ)} of {len(names)} output files reproduce.")
    for n in differ:
        print(f"  DIFFERS: {n}" + (" (new)" if n not in before else " (not written)" if n not in after else ""))
    if "--no-latex" not in sys.argv and not failed:
        print()
        failed += [] if compile_manuscript() else ["latex"]
    if failed or differ:
        print(f"\nFAILED: {len(failed)} step(s), {len(differ)} differing output(s)")
        return 1
    print("\nAll steps ran and every output reproduces.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
