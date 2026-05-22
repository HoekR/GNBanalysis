"""CLI helper to list saved RPP results and metadata.

Usage:
    python -m republic_utils.rpp_analysis.cli list
    python -m republic_utils.rpp_analysis.cli list --out results_list.tsv

The TSV export uses pandas `to_csv(..., sep='\t')`.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import yaml
from typing import List, Dict, Any


RESULTS = Path("results")
META_DIR = RESULTS / "metadata"


def find_runs() -> List[Dict[str, Any]]:
    rows = []
    if not META_DIR.exists():
        return rows
    for p in sorted(META_DIR.glob("*.yaml")):
        try:
            data = yaml.safe_load(p.read_text(encoding="utf8")) or {}
        except Exception:
            data = {}
        run_hash = data.get("run_hash") or p.stem
        kind = data.get("kind") or "?"
        name = data.get("name") or "?"
        # prefer parquet, else csv
        candidate_parquet = RESULTS / kind / str(name) / f"{run_hash}.parquet"
        candidate_csv = RESULTS / kind / str(name) / f"{run_hash}.csv"
        data_path = None
        if candidate_parquet.exists():
            data_path = str(candidate_parquet)
        elif candidate_csv.exists():
            data_path = str(candidate_csv)
        else:
            # try to find any file with the hash in the folder
            folder = RESULTS / kind / str(name)
            if folder.exists():
                found = list(folder.glob(f"{run_hash}.*"))
                if found:
                    data_path = str(found[0])

        rows.append(
            {
                "run_hash": run_hash,
                "kind": kind,
                "name": str(name),
                "data_path": data_path or "(missing)",
                "meta_path": str(p),
                "config": data.get("config"),
            }
        )
    return rows


def print_table(rows: List[Dict[str, Any]]) -> None:
    if not rows:
        print("No results metadata found in results/metadata")
        return
    # compute column widths
    headers = ["run_hash", "kind", "name", "data_path"]
    widths = {h: max(len(h), *(len(str(r.get(h, ""))) for r in rows)) for h in headers}
    fmt = "  ".join("{:%d}" % widths[h] for h in headers)
    print(fmt.format(*headers))
    print("-" * (sum(widths.values()) + 2 * (len(headers) - 1)))
    for r in rows:
        print(fmt.format(r["run_hash"], r["kind"], r["name"], r["data_path"]))


def export_tsv(rows: List[Dict[str, Any]], out_path: Path) -> None:
    try:
        import pandas as pd

        df = pd.DataFrame(rows)
        # ensure a simple representation for config
        df["config"] = df["config"].apply(lambda c: json.dumps(c, ensure_ascii=False) if c is not None else "")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, sep="\t", index=False)
        print(f"Wrote TSV -> {out_path}")
    except Exception as e:
        print("Failed to export TSV via pandas:", e)


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rpp-list")
    p.add_argument("command", choices=["list"], nargs="?", default="list")
    p.add_argument("--out", help="optional output path for TSV (tab-separated)")
    p.add_argument("--json", action="store_true", help="print JSON output")
    args = p.parse_args(argv)

    rows = find_runs()
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    if args.out:
        export_tsv(rows, Path(args.out))
    print_table(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
