"""Read backup manifest.json files and export decision statistics (stdlib only)."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

TZ8 = timezone(timedelta(hours=8))
NG_LABELS = {
    "Stain": "髒污",
    "Missing": "缺錫",
    "Insufficient": "少錫",
    "Slump": "錫膏塌陷",
    "Foreign_object": "異物",
    "Bridge": "短路／橋接",
    "missing_qualified_solder_paste": "未偵測到符合門檻的錫膏",
    "multiple_qualified_solder_paste": "多個符合門檻的錫膏",
    "low volume": "體積過低",
    "high volume": "體積過高",
    "low area": "面積過低",
    "high area": "面積過高",
    "low height": "高度過低",
    "high height": "高度過高",
    "shift": "位置偏移超限",
    "unspecified_ng": "未記錄 NG 類別",
}


def category_rows(reasons, normal_ng):
    """Count each recorded category once per NG row; categories may overlap."""
    categories = Counter()
    for (outcome, reason), count in reasons.items():
        if outcome != "normal":
            continue
        names = {name.strip() for name in reason.split(",") if name.strip()}
        names = {"Foreign_object" if n == "Foreign_Object" else n for n in names}
        for name in names or {"unspecified_ng"}:
            categories[name] += count
    return [
        {
            "category": name,
            "category_zh": NG_LABELS.get(name, name),
            "ng_count": count,
            "pct_of_normal_ng": round(100 * count / normal_ng, 4) if normal_ng else "",
        }
        for name, count in categories.most_common()
    ]


def read_manifest(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data.get("schema_version") != 1:
        raise ValueError("Unsupported schema_version")
    if data.get("outcome") not in {"normal", "fallback"}:
        raise ValueError("Unknown outcome")
    items = data["csv_results"]
    if not isinstance(items, list) or not items:
        raise ValueError("csv_results must be a nonempty list")
    codes = []
    names = set()
    for item in items:
        name = item["source_csv"]
        if name in names:
            raise ValueError(f"Duplicate source_csv: {name}")
        names.add(name)
        values = item["result_codes"]
        if not isinstance(values, list) or any(
            type(code) is not int or code not in (22, 23) for code in values
        ):
            raise ValueError("result_codes must contain only integers 22/23")
        codes.extend(values)
    ok, ng = codes.count(22), codes.count(23)
    counts = data.get("counts", {})
    if not isinstance(counts, dict) or any(
        type(value) is not int or value < 0 for value in counts.values()
    ):
        raise ValueError("counts must contain nonnegative integers")
    for key, actual in (("pass_count", ok), ("fail_count", ng)):
        if key in counts and counts[key] != actual:
            raise ValueError(f"{key} disagrees with result_codes")
    defects = Counter(
        {k: v for k, v in counts.items() if k not in {"pass_count", "fail_count"}}
    )
    if sum(defects.values()) > ng:
        raise ValueError("Defect counts exceed NG rows")
    if data["outcome"] == "fallback":
        if ok:
            raise ValueError("Fallback contains OK rows")
        defects = Counter({data.get("reason") or "unspecified_fallback": ng})
    else:
        defects["unspecified_ng"] += ng - sum(defects.values())
    timestamp = datetime.fromtimestamp(data["created_at"], TZ8)
    row = {
        "manifest_path": str(path),
        "job_id": data["job_id"],
        "run_id": data.get("inspection_metadata", {}).get("run_id", ""),
        "created_at": timestamp.isoformat(),
        "date": timestamp.date().isoformat(),
        "outcome": data["outcome"],
        "reason": data.get("reason") or "",
        "csv_count": len(items),
        "total_count": ok + ng,
        "ok_count": ok,
        "ng_count": ng,
        "ng_rate_pct": round(100 * ng / (ok + ng), 4) if ok + ng else "",
    }
    return row, defects


def aggregate(rows):
    result = []
    for outcome in ("all", "normal", "fallback"):
        selected = [r for r in rows if outcome == "all" or r["outcome"] == outcome]
        ok = sum(r["ok_count"] for r in selected)
        ng = sum(r["ng_count"] for r in selected)
        result.append(
            {
                "outcome": outcome,
                "manifest_count": len(selected),
                "csv_count": sum(r["csv_count"] for r in selected),
                "total_count": ok + ng,
                "ok_count": ok,
                "ng_count": ng,
                "ng_rate_pct": round(100 * ng / (ok + ng), 4) if ok + ng else "",
            }
        )
    return result


def collect(root, start=None, end=None):
    rows, errors = [], []
    reasons = Counter()
    paths = [root] if root.is_file() else sorted(root.rglob("manifest.json"))
    for path in paths:
        try:
            row, defects = read_manifest(path)
            if start and row["date"] < start:
                continue
            if end and row["date"] > end:
                continue
            rows.append(row)
            for reason, count in defects.items():
                if count:
                    reasons[row["outcome"], reason] += count
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            OverflowError,
        ) as exc:
            errors.append({"manifest_path": str(path), "error": str(exc)})
    return rows, reasons, errors


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backup", type=Path, help="Backup folder or one manifest.json")
    parser.add_argument("--output", type=Path, default=Path("manifest_reports"))
    parser.add_argument("--start-date", type=date.fromisoformat)
    parser.add_argument("--end-date", type=date.fromisoformat)
    args = parser.parse_args(argv)
    root = args.backup.expanduser().resolve()
    if not root.exists():
        parser.error(f"Input does not exist: {root}")
    if root.is_file() and root.name != "manifest.json":
        parser.error("Input file must be named manifest.json")
    if args.start_date and args.end_date and args.start_date > args.end_date:
        parser.error("start-date must be <= end-date")
    output = args.output.expanduser().resolve()
    if output == root or root in output.parents:
        parser.error("Output must be outside the backup input")
    rows, reasons, errors = collect(
        root,
        str(args.start_date) if args.start_date else None,
        str(args.end_date) if args.end_date else None,
    )
    output.mkdir(parents=True, exist_ok=True)
    totals = aggregate(rows)
    write_csv(output / "summary.csv", totals, list(totals[0]))
    fields = [
        "manifest_path",
        "job_id",
        "run_id",
        "created_at",
        "date",
        "outcome",
        "reason",
        "csv_count",
        "total_count",
        "ok_count",
        "ng_count",
        "ng_rate_pct",
    ]
    write_csv(output / "manifests.csv", rows, fields)
    days = defaultdict(list)
    for row in rows:
        days[row["date"]].append(row)
    daily = [
        {"date": day, **total} for day in sorted(days) for total in aggregate(days[day])
    ]
    write_csv(output / "daily.csv", daily, ["date", *totals[0]])
    ng_totals = {r["outcome"]: r["ng_count"] for r in totals}
    reason_rows = [
        {
            "outcome": outcome,
            "reason": reason,
            "ng_count": count,
            "pct_of_outcome_ng": round(100 * count / ng_totals[outcome], 4),
        }
        for (outcome, reason), count in reasons.most_common()
    ]
    write_csv(
        output / "ng_reasons.csv",
        reason_rows,
        ["outcome", "reason", "ng_count", "pct_of_outcome_ng"],
    )
    categories = category_rows(reasons, ng_totals["normal"])
    write_csv(
        output / "ng_categories.csv",
        categories,
        ["category", "category_zh", "ng_count", "pct_of_normal_ng"],
    )
    write_csv(output / "errors.csv", errors, ["manifest_path", "error"])
    for total in totals:
        print(
            f"{total['outcome']}: manifests={total['manifest_count']}, "
            f"OK={total['ok_count']}, NG={total['ng_count']}, "
            f"NG%={total['ng_rate_pct']}"
        )
    print(f"Skipped invalid manifests: {len(errors)}; reports: {output}")
    if not rows:
        print("No valid manifests matched; this is not evidence of zero NG.")
    return 1 if errors or not rows else 0


if __name__ == "__main__":
    raise SystemExit(main())
