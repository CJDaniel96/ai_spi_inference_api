"""Recheck exported CSV area values for selected components (stdlib only)."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

SUMMARY_FIELDS = [
    "component_name",
    "area_low",
    "area_high",
    "matched_count",
    "excluded_ai_ng_count",
    "invalid_count",
    "total_count",
    "ok_count",
    "low_ng_count",
    "high_ng_count",
    "ng_count",
    "ok_rate_pct",
    "ng_rate_pct",
    "min_area",
    "max_area",
    "mean_area",
    "scope",
]
DETAIL_FIELDS = [
    "source_csv",
    "csv_row",
    "component_name",
    "img_name",
    "insp_area",
    "area_low",
    "area_high",
    "area_result",
    "direction",
    "original_is_pass",
]
ERROR_FIELDS = ["source_csv", "csv_row", "component_name", "error"]


def number(value):
    try:
        parsed = Decimal(str(value).strip())
    except InvalidOperation as exc:
        raise ValueError(f"Invalid area value: {value!r}") from exc
    if not parsed.is_finite():
        raise ValueError(f"Non-finite area value: {value!r}")
    return parsed


def threshold(value):
    try:
        result = number(value)
        if result < 0:
            raise ValueError("Area limits must be nonnegative")
        return result
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def text_number(value):
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def csv_files(root):
    if root.is_file():
        return [root]
    folders = (
        [root]
        if root.name.lower() == "exported"
        else sorted(p for p in root.rglob("exported") if p.is_dir())
    )
    if folders:
        return sorted(
            {
                p
                for folder in folders
                for p in folder.rglob("*")
                if p.is_file() and p.suffix.lower() == ".csv"
            }
        )
    # Also accept a flat directory of copied exported CSVs.
    return sorted(
        p for p in root.iterdir() if p.is_file() and p.suffix.lower() == ".csv"
    )


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        columns = reader.fieldnames or []
        if len(columns) != len(set(columns)):
            raise ValueError("Duplicate CSV columns")
        missing = {"component_name", "insp_area"} - set(columns)
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
        rows = list(reader)
    for line, row in enumerate(rows, 2):
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"Malformed CSV row {line}")
    return rows


def appearance_ok(row):
    try:
        checks = json.loads(row.get("ai_rule_checks", ""))
    except (ValueError, TypeError) as exc:
        raise ValueError(
            "Missing or invalid ai_rule_checks for appearance filter"
        ) from exc
    if not isinstance(checks, list) or any(not isinstance(c, dict) for c in checks):
        raise ValueError("ai_rule_checks must be a list of objects")
    matches = [c for c in checks if c.get("rule") == "yolo_obb"]
    if len(matches) != 1 or type(matches[0].get("passed")) is not bool:
        raise ValueError("Missing or ambiguous yolo_obb passed flag")
    return matches[0]["passed"]


def collect(paths, components, low, high, *, appearance_only=False):
    counts = {component: Counter() for component in components}
    details, errors = [], []
    for path in paths:
        try:
            rows = read_csv(path)
        except (OSError, ValueError, csv.Error) as exc:
            errors.append({"source_csv": str(path), "error": str(exc)})
            continue
        for line, row in enumerate(rows, 2):
            component = row["component_name"].strip()
            if component not in counts:
                continue
            count = counts[component]
            count["matched_count"] += 1
            try:
                if appearance_only and not appearance_ok(row):
                    count["excluded_ai_ng_count"] += 1
                    continue
                value = number(row["insp_area"])
            except ValueError as exc:
                count["invalid_count"] += 1
                errors.append(
                    {
                        "source_csv": str(path),
                        "csv_row": line,
                        "component_name": component,
                        "error": str(exc),
                    }
                )
                continue
            direction = "low" if value < low else "high" if value > high else ""
            result = "NG" if direction else "OK"
            count["total_count"] += 1
            count["ng_count" if direction else "ok_count"] += 1
            if direction:
                count[f"{direction}_ng_count"] += 1
            details.append(
                {
                    "source_csv": str(path),
                    "csv_row": line,
                    "component_name": component,
                    "img_name": row.get("img_name", ""),
                    "insp_area": text_number(value),
                    "area_low": text_number(low),
                    "area_high": text_number(high),
                    "area_result": result,
                    "direction": direction,
                    "original_is_pass": row.get("is_pass", ""),
                }
            )
    return counts, details, errors


def summary_rows(counts, details, low, high, *, appearance_only=False):
    for component, count in counts.items():
        values = [
            Decimal(row["insp_area"])
            for row in details
            if row["component_name"] == component
        ]
        total = count["total_count"]
        yield {
            "component_name": component,
            "area_low": text_number(low),
            "area_high": text_number(high),
            **{key: count[key] for key in SUMMARY_FIELDS[3:11]},
            "ok_rate_pct": round(100 * count["ok_count"] / total, 4) if total else "",
            "ng_rate_pct": round(100 * count["ng_count"] / total, 4) if total else "",
            "min_area": text_number(min(values)) if values else "",
            "max_area": text_number(max(values)) if values else "",
            "mean_area": text_number(round(sum(values) / total, 4)) if total else "",
            "scope": "appearance_ok" if appearance_only else "all",
        }


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", type=Path, help="Exported CSV, exported folder or backup root"
    )
    parser.add_argument(
        "--component",
        nargs="+",
        required=True,
        help="Exact component_name(s), e.g. U0500 U0900",
    )
    parser.add_argument(
        "--low", type=threshold, required=True, help="Inclusive minimum area (percent)"
    )
    parser.add_argument(
        "--high", type=threshold, required=True, help="Inclusive maximum area (percent)"
    )
    parser.add_argument(
        "--appearance-ok-only",
        action="store_true",
        help="Include only rows with yolo_obb.passed=true",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("component_area_reports"),
        help="Directory for component_area_*.csv reports",
    )
    args = parser.parse_args(argv)
    root = args.input.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not root.exists():
        parser.error(f"Input does not exist: {root}")
    if root.is_file() and root.suffix.lower() != ".csv":
        parser.error("Input file must be a CSV")
    if args.low > args.high:
        parser.error("low must be <= high")
    components = list(dict.fromkeys(name.strip() for name in args.component))
    if any(not name for name in components):
        parser.error("component names must not be empty")
    input_dir = root.parent if root.is_file() else root
    if output.is_relative_to(input_dir):
        parser.error("Output must be outside the input directory")
    if output.exists() and not output.is_dir():
        parser.error("Output must be a directory")
    # Processed CSV audit fields can contain large JSON arrays of detections.
    csv.field_size_limit(max(csv.field_size_limit(), 16 * 1024 * 1024))
    paths = csv_files(root)
    counts, details, errors = collect(
        paths, components, args.low, args.high, appearance_only=args.appearance_ok_only
    )
    summary = list(
        summary_rows(
            counts,
            details,
            args.low,
            args.high,
            appearance_only=args.appearance_ok_only,
        )
    )
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "component_area_summary.csv", summary, SUMMARY_FIELDS)
    write_csv(output / "component_area_details.csv", details, DETAIL_FIELDS)
    write_csv(output / "component_area_errors.csv", errors, ERROR_FIELDS)
    scope = (
        "appearance-AI OK rows only" if args.appearance_ok_only else "all matching rows"
    )
    print(f"Area-only assessment: {scope}; CSV files={len(paths)}")
    for row in summary:
        print(
            f"{row['component_name']}: total={row['total_count']}, "
            f"OK={row['ok_count']}, NG={row['ng_count']} "
            f"(low={row['low_ng_count']}, high={row['high_ng_count']}), "
            f"invalid={row['invalid_count']}, "
            f"AI NG excluded={row['excluded_ai_ng_count']}"
        )
    print(f"Errors={len(errors)}; reports: {output}")
    missing = [name for name, count in counts.items() if not count["total_count"]]
    if missing:
        print(f"No valid included area values for: {', '.join(missing)}")
    return 1 if errors or missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
