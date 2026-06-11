#!/usr/bin/env python3
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path


def _docstring_line_ranges(source: str) -> set[int]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    lines: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if not node.body:
            continue
        first = node.body[0]
        if not isinstance(first, ast.Expr):
            continue
        val = first.value
        if isinstance(val, ast.Constant) and isinstance(val.value, str):
            end = getattr(first, "end_lineno", first.lineno)
            for ln in range(first.lineno, end + 1):
                lines.add(ln)
    return lines


def _strip_line_comments(source: str) -> str:
    out: list[str] = []
    for line in source.splitlines(True):
        if line.lstrip().startswith("#!"):
            out.append(line)
            continue
        in_str = False
        quote = ""
        escaped = False
        cut = len(line)
        for i, ch in enumerate(line):
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == quote:
                    in_str = False
                continue
            if ch in ("'", '"'):
                in_str = True
                quote = ch
                continue
            if ch == "#":
                cut = i
                break
        cleaned = line[:cut].rstrip()
        if cleaned:
            out.append(cleaned + ("\n" if line.endswith("\n") else ""))
        elif line.endswith("\n"):
            out.append("\n")
    return "".join(out)


def strip_source(source: str) -> str:
    doc_lines = _docstring_line_ranges(source)
    if doc_lines:
        kept = []
        for i, line in enumerate(source.splitlines(True), 1):
            if i not in doc_lines:
                kept.append(line)
        source = "".join(kept)
    source = _strip_line_comments(source)
    source = re.sub(r"\n{3,}", "\n\n", source)
    return source


def _project_py_files(root: Path) -> list[Path]:
    skip = {".venv", "venv", "__pycache__", ".git"}
    out: list[Path] = []
    for path in root.rglob("*.py"):
        if any(part in skip for part in path.parts):
            continue
        out.append(path)
    return out


def strip_file(path: Path) -> bool:
    original = path.read_text(encoding="utf-8")
    stripped = strip_source(original)
    if stripped != original:
        path.write_text(stripped, encoding="utf-8")
        return True
    return False


def main(argv: list[str]) -> int:
    root = Path(__file__).resolve().parent.parent
    if len(argv) > 1:
        targets: list[Path] = []
        for arg in argv[1:]:
            p = (root / arg).resolve() if not Path(arg).is_absolute() else Path(arg)
            if p.is_dir():
                targets.extend(
                    x for x in p.rglob("*.py") if not any(s in x.parts for s in (".venv", "venv"))
                )
            elif p.is_file():
                targets.append(p)
    else:
        targets = _project_py_files(root)
    changed = 0
    for path in sorted(set(targets)):
        if "strip_comments" in path.name:
            continue
        if strip_file(path):
            print(path.relative_to(root))
            changed += 1
    print(f"Updated {changed} file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
