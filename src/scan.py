#!/usr/bin/env python3
"""Metric scanner: report per-function code metrics for Python files.

Examples:
    python src/scan.py src/
    python src/scan.py app.py utils/ --only-flagged
    python src/scan.py . --format csv --out results/metrics_scan.csv
    python src/scan.py . --format json --fail-on security
    python src/scan.py . --max-cc 15 --max-nesting 5 --sort maintainability

Exit codes: 0 = ok, 1 = --fail-on condition met, 2 = bad arguments.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tokenize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # find metrics.py next to this file
from metrics import DEFAULT_THRESHOLDS, RULES, analyze_source

DEFAULT_EXCLUDES = {
    ".git", ".hg", ".svn", ".venv", "venv", "env", ".env", "__pycache__",
    "node_modules", "build", "dist", ".tox", ".mypy_cache", ".pytest_cache",
    "site-packages",
}

SORT_KEYS = {
    "location": lambda m: (m.file, m.line),
    "cyclomatic": lambda m: -m.cyclomatic,
    "nesting": lambda m: -m.max_nesting,
    "maintainability": lambda m: m.maintainability,
    "sloc": lambda m: -m.sloc,
    "findings": lambda m: (-m.n_security, -m.n_smells),
}


# --------------------------------------------------------------------------
# File discovery + scanning
# --------------------------------------------------------------------------


def iter_python_files(paths, excludes):
    for path in paths:
        if os.path.isfile(path):
            yield path
            continue
        if not os.path.isdir(path):
            print(f"warning: no such file or directory: {path}", file=sys.stderr)
            continue
        for root, dirs, files in os.walk(path):
            dirs[:] = sorted(d for d in dirs if d not in excludes and not d.endswith(".egg-info"))
            for name in sorted(files):
                if name.endswith(".py"):
                    yield os.path.join(root, name)


def scan(paths, excludes, thresholds):
    """Return (metrics, errors, n_files)."""
    metrics, errors, n_files = [], [], 0
    for path in iter_python_files(paths, excludes):
        n_files += 1
        try:
            display = os.path.relpath(path).replace(os.sep, "/")
        except ValueError:  # Windows: path on a different drive
            display = path
        try:
            with tokenize.open(path) as fh:  # honours PEP 263 encoding cookies
                source = fh.read()
            metrics.extend(analyze_source(source, display, thresholds))
        except SyntaxError as exc:
            errors.append({"file": display, "error": f"SyntaxError line {exc.lineno}: {exc.msg}"})
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            errors.append({"file": display, "error": f"{type(exc).__name__}: {exc}"})
    return metrics, errors, n_files


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------


def summary(metrics, errors, n_files):
    funcs = [m for m in metrics if m.kind == "function"]
    return {
        "files_scanned": n_files,
        "files_with_errors": len(errors),
        "functions": len(funcs),
        "flagged": sum(bool(m.flags) for m in metrics),
        "smells": sum(m.n_smells for m in metrics),
        "security_findings": sum(m.n_security for m in metrics),
        "avg_cyclomatic": round(sum(m.cyclomatic for m in funcs) / len(funcs), 2) if funcs else 0,
        "avg_maintainability": round(sum(m.maintainability for m in funcs) / len(funcs), 2) if funcs else 0,
    }


def write_table(metrics, errors, n_files, out):
    headers = ["location", "function", "sloc", "cc", "nest", "MI", "smells", "sec", "flags"]
    rows = [[
        f"{m.file}:{m.line}", m.name, str(m.sloc), str(m.cyclomatic), str(m.max_nesting),
        f"{m.maintainability:.0f}", str(m.n_smells), str(m.n_security), ",".join(m.flags) or "-",
    ] for m in metrics]

    if rows:
        widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
        numeric = {2, 3, 4, 5, 6, 7}
        fmt = lambda cells: "  ".join(
            c.rjust(widths[i]) if i in numeric else c.ljust(widths[i]) for i, c in enumerate(cells)
        ).rstrip()
        out.write(fmt(headers) + "\n")
        out.write("  ".join("-" * w for w in widths) + "\n")
        for r in rows:
            out.write(fmt(r) + "\n")
    else:
        out.write("No functions to report.\n")

    findings = [(m, f) for m in metrics for f in m.findings]
    if findings:
        out.write("\nFindings\n--------\n")
        findings.sort(key=lambda mf: (mf[1].kind != "security", mf[0].file, mf[1].line))
        for m, f in findings:
            tag = "SECURITY" if f.kind == "security" else "smell   "
            out.write(f"{tag}  {m.file}:{f.line}  [{f.rule}] {f.message}  (in {m.name})\n")

    if errors:
        out.write("\nCould not analyze\n-----------------\n")
        for e in errors:
            out.write(f"{e['file']}: {e['error']}\n")

    s = summary(metrics, errors, n_files)
    out.write(
        f"\n{s['files_scanned']} files, {s['functions']} functions, {s['flagged']} flagged, "
        f"{s['security_findings']} security findings, {s['smells']} smells | "
        f"avg CC {s['avg_cyclomatic']}, avg MI {s['avg_maintainability']}\n"
    )


def write_json(metrics, errors, n_files, out):
    payload = {
        "summary": summary(metrics, errors, n_files),
        "errors": errors,
        "functions": [m.to_dict() for m in metrics],
    }
    json.dump(payload, out, indent=2)
    out.write("\n")


CSV_FIELDS = [
    "file", "name", "kind", "line", "end_line", "sloc", "comment_lines", "comment_ratio",
    "has_docstring", "params", "returns", "cyclomatic", "max_nesting", "halstead_volume",
    "halstead_difficulty", "halstead_effort", "maintainability", "n_smells", "n_security",
]


def write_csv(metrics, errors, n_files, out):
    """One row per function, one column per rule: ready to use as model features."""
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(CSV_FIELDS + list(RULES) + ["flags"])
    for m in metrics:
        d = m.to_dict()
        counts = m.rule_counts()
        writer.writerow([d[f] for f in CSV_FIELDS] + [counts[r] for r in RULES] + [";".join(m.flags)])
    for e in errors:
        print(f"warning: {e['file']}: {e['error']}", file=sys.stderr)


WRITERS = {"table": write_table, "json": write_json, "csv": write_csv}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def build_parser():
    p = argparse.ArgumentParser(
        description="Scan Python files and report per-function code metrics, bug smells "
                    "and security findings.")
    p.add_argument("paths", nargs="+", help="files or directories to scan")
    p.add_argument("--format", choices=WRITERS, default="table", help="output format (default: table)")
    p.add_argument("--out", help="write output to this file instead of stdout")
    p.add_argument("--sort", choices=SORT_KEYS, default="location", help="row order (default: location)")
    p.add_argument("--only-flagged", action="store_true",
                   help="only list functions that crossed a threshold or have findings")
    p.add_argument("--include-module", action="store_true",
                   help="also list module-level code as a '<module>' row")
    p.add_argument("--exclude", action="append", default=[], metavar="DIR",
                   help="directory name to skip (repeatable)")
    p.add_argument("--fail-on", choices=["none", "security", "any"], default="none",
                   help="exit 1 if security findings (or any flag/finding) exist")

    t = DEFAULT_THRESHOLDS
    p.add_argument("--max-cc", type=int, default=t["cyclomatic"], help=f"cyclomatic limit (default {t['cyclomatic']})")
    p.add_argument("--max-nesting", type=int, default=t["max_nesting"], help=f"nesting limit (default {t['max_nesting']})")
    p.add_argument("--max-sloc", type=int, default=t["sloc"], help=f"lines-of-code limit (default {t['sloc']})")
    p.add_argument("--max-params", type=int, default=t["params"], help=f"parameter limit (default {t['params']})")
    p.add_argument("--min-mi", type=float, default=t["maintainability"],
                   help=f"maintainability index floor (default {t['maintainability']})")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    thresholds = {
        "cyclomatic": args.max_cc,
        "max_nesting": args.max_nesting,
        "sloc": args.max_sloc,
        "params": args.max_params,
        "maintainability": args.min_mi,
    }
    metrics, errors, n_files = scan(args.paths, DEFAULT_EXCLUDES | set(args.exclude), thresholds)

    # Module rows are hidden by default, unless module-level code has findings.
    if not args.include_module:
        metrics = [m for m in metrics if m.kind == "function" or m.findings]
    if args.only_flagged:
        metrics = [m for m in metrics if m.flags or m.findings]
    metrics.sort(key=SORT_KEYS["location"])
    metrics.sort(key=SORT_KEYS[args.sort])  # stable: ties stay in file order

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="") as fh:
            WRITERS[args.format](metrics, errors, n_files, fh)
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        WRITERS[args.format](metrics, errors, n_files, sys.stdout)

    if args.fail_on == "security" and any(m.n_security for m in metrics):
        return 1
    if args.fail_on == "any" and any(m.flags or m.findings for m in metrics):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
