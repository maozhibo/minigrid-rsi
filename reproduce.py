"""MiniGrid RSI | Python 3.10

    python -m pip install -r requirements.txt
    python reproduce.py
    python test_audit.py

All data and networks are generated locally. To compare two independent runs:

    python reproduce.py --out run2 --compare results

Use --figures for optional plots and replay (set CJK_FONT outside Windows).
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from report import summarize

HERE = Path(__file__).resolve().parent
TABLES = ("rounds.csv", "test.csv", "validation.csv", "baseline_val.csv",
          "supplement/test.csv", "supplement/rounds.csv")
RECORDS = ("lineage.json", "selector.json", "audit_summary.json")


def step(*args):
    print("Running", *args, flush=True)
    subprocess.run([sys.executable, *args], cwd=HERE, check=True)


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        if path.suffix == ".csv":
            return list(csv.reader(stream))
        return json.load(stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("results"),
                        help="New directory to create (default: results)")
    parser.add_argument("--compare", type=Path, help="Optional previous run directory")
    parser.add_argument("--figures", action="store_true", help="Also generate plots and replay")
    args = parser.parse_args()
    target = args.out.resolve()
    if target.exists():
        parser.error("Choose a new output directory with --out")
    files = TABLES + RECORDS
    if args.compare:
        missing = [name for name in files if not (args.compare / name).is_file()]
        if missing:
            parser.error("Missing reference files: " + ", ".join(missing))

    step("train.py", "--out", target)
    step("supplement.py", "--root", target)
    step("selector.py", target)
    step("audit.py", target, "--selector")
    step("trace.py", target)
    summarize(target)
    step("context.py", target)
    if args.figures:
        step("replay.py", target)
        step("plot.py", target)
    if args.compare:
        diffs = [name for name in files if read(target / name) != read(args.compare / name)]
        if diffs:
            raise SystemExit("DIFFERENT (check library versions and hardware): " + ", ".join(diffs))
        print("MATCH: six result tables, model lineage, selector and audit summary.")
    print("Done. Inspect", target / "trace.html")


if __name__ == "__main__":
    main()
