#!/usr/bin/env python3
"""
Build `exercises/` and `solutions/` notebooks from one source of truth in `src/`.

Why one source?  If exercises and solutions were edited separately they would
drift apart (a bug fixed in one, not the other). Here every lesson is written
ONCE, as a plain-text "percent-format" Python file, and this script derives
both notebooks from it.

Source format (src/<module>/<lesson>.py)
----------------------------------------
    # %% [markdown]          <- starts a markdown cell; lines are "# text"
    # # Title
    # %%                     <- starts a code cell
    x = 1

Inside a code cell, mark the part the learner must write:

    # TODO-BEGIN
    # TODO: compute the gradient in x.       <- kept in BOTH versions (the instructions)
    #   Why float64? gradients can be negative.  (indented "#   " continues the TODO)
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0)    <- solution only
    #STUB gx = None                           <- exercise only ("#STUB " is stripped)
    # TODO-END

If a block has no #STUB lines, the exercise gets `pass  # <- your code here`.

Usage:  python tools/build.py            (builds everything)
        python tools/build.py src/part1/03_tensors.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

CELL_RE = re.compile(r"^# %%(?P<md> \[markdown\])?\s*$")


def parse_cells(text: str):
    """Split a percent-format file into [(kind, [lines])]."""
    cells, kind, buf = [], None, []
    for line in text.splitlines():
        m = CELL_RE.match(line)
        if m:
            if kind is not None:
                cells.append((kind, buf))
            kind, buf = ("markdown" if m.group("md") else "code"), []
            continue
        if kind is None:  # header text before first cell (module docstring etc.) -> skip
            continue
        buf.append(line)
    if kind is not None:
        cells.append((kind, buf))
    return cells


def md_lines(lines):
    out = []
    for ln in lines:
        if ln.startswith("# "):
            out.append(ln[2:])
        elif ln.strip() == "#":
            out.append("")
        else:
            out.append(ln)
    return _trim(out)


def _trim(lines):
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def render_code(lines, mode: str):
    """mode = 'solution' | 'exercise'."""
    out, in_block, block = [], False, []
    for ln in lines:
        s = ln.strip()
        if s == "# TODO-BEGIN":
            in_block, block = True, []
            continue
        if s == "# TODO-END":
            in_block = False
            indent = re.match(r"\s*", next((b for b in block if b.strip()), "")).group(0)
            instr = [b for b in block if b.strip().startswith("# TODO") or b.strip().startswith("#   ")]
            stubs = [b for b in block if b.strip().startswith("#STUB")]
            body = [b for b in block if b not in instr and b not in stubs]
            if mode == "solution":
                out += instr
                out += body
            else:
                out += instr
                if stubs:
                    for st in stubs:
                        ind = re.match(r"\s*", st).group(0)
                        out.append(ind + st.strip()[len("#STUB"):].lstrip())
                else:
                    out.append(indent + "pass  # <- your code here")
            continue
        if in_block:
            block.append(ln)
        else:
            out.append(ln)
    if in_block:
        raise ValueError("unterminated TODO-BEGIN block")
    return _trim(out)


def to_notebook(cells, mode):
    nb_cells = []
    for kind, lines in cells:
        if kind == "markdown":
            src = md_lines(lines)
            if not src:
                continue
            nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": _join(src)})
        else:
            src = render_code(lines, mode)
            if not src:
                continue
            nb_cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                             "outputs": [], "source": _join(src)})
    banner = ("> 🧩 **EXERCISE version.** Fill in every `TODO` block. "
              "Stuck? The matching notebook in `solutions/` has the full code."
              if mode == "exercise" else
              "> ✅ **SOLUTION version.** The `TODO` comments are kept so you can see what the exercise asked; "
              "the code under them is one good answer, not the only one.")
    nb_cells.insert(1 if nb_cells and nb_cells[0]["cell_type"] == "markdown" else 0,
                    {"cell_type": "markdown", "metadata": {}, "source": [banner]})
    for i, c in enumerate(nb_cells):
        c["id"] = f"{mode[:3]}-{i:03d}"
    return {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _join(lines):
    return [ln + "\n" for ln in lines[:-1]] + [lines[-1]] if lines else []


def build_one(src_path: Path):
    rel = src_path.relative_to(SRC).with_suffix(".ipynb")
    cells = parse_cells(src_path.read_text(encoding="utf-8"))
    for mode, folder in (("exercise", "exercises"), ("solution", "solutions")):
        dst = ROOT / folder / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(to_notebook(cells, mode), indent=1, ensure_ascii=False) + "\n",
                       encoding="utf-8")
    return rel


def main(argv):
    paths = [Path(a).resolve() for a in argv] or sorted(SRC.rglob("*.py"))
    for p in paths:
        print("built", build_one(p))


if __name__ == "__main__":
    main(sys.argv[1:])
