#!/usr/bin/env python3
"""
Execute solution notebooks top-to-bottom and report pass/fail (a smoke test).
Exercise notebooks are only checked for valid Python syntax.

    python tools/check.py                      # all solutions
    python tools/check.py solutions/part1/03_tensors.ipynb
Set DLWPT_FAST=1 so lessons shrink epochs/datasets (each lesson reads this flag).
"""
import ast, json, os, sys, time
from pathlib import Path
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]

def syntax_ok(nb_path):
    nb = json.loads(Path(nb_path).read_text())
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            src = "".join(c["source"])
            src = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("!", "%")))
            ast.parse(src)

def run(nb_path, timeout=1800):
    nb = nbformat.read(nb_path, as_version=4)
    os.environ.setdefault("MPLBACKEND", "Agg")
    t = time.time()
    NotebookClient(nb, timeout=timeout, kernel_name="python3",
                   resources={"metadata": {"path": str(Path(nb_path).parent)}}).execute()
    out = Path(os.environ.get("DLWPT_EXEC_DIR", "/tmp/executed")) / Path(nb_path).name
    out.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, out)
    return time.time() - t

if __name__ == "__main__":
    paths = sys.argv[1:] or sorted(str(p) for p in (ROOT / "solutions").rglob("*.ipynb"))
    for p in paths:
        ex = p.replace("solutions", "exercises")
        try:
            syntax_ok(ex)
            dt = run(p)
            print(f"PASS {dt:6.1f}s {p}")
        except Exception as e:
            msg = str(e).strip().splitlines()
            print(f"FAIL {p}\n   " + "\n   ".join(msg[-25:]))
