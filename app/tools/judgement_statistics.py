"""Summarize recorded SPI checks and independent measurement results."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from app.tools.measurement_statistics import (
    METRICS,
    appearance_ok,
    audit_checks,
    load_manifest,
    metric_excess,
    number,
    read_processed,
)

LABELS = (
    "模型外觀",
    "面積實判",
    "體積實判",
    "最終結果",
    "面積全量重算",
    "體積全量重算",
)


def recorded(checks, metric):
    flags = [c.get("passed") for c in checks if c.get("rule") == metric]
    if not flags:
        return None
    if len(flags) != 1 or type(flags[0]) is not bool:
        raise ValueError(f"Invalid {metric} checks")
    return flags[0]


def recalculate(row, metric, metadata):
    source = metadata.get("limit_source")
    if source == "csv":
        return metric_excess(row, metric) is None
    if source != "component_rules":
        return None
    rules = metadata.get("policy", {}).get("component_rules")
    if not rules:
        return None
    name = row["component_name"].strip()
    if not name:
        raise ValueError("Missing component_name")
    limits = rules["components"].get(name, rules["others"])[metric]
    value = number(row[METRICS[metric][2]], metric)
    return number(limits["min_pct"], "min") <= value <= number(limits["max_pct"], "max")


def decisions(row, metadata):
    checks = audit_checks(row)
    return (
        appearance_ok(checks),
        recorded(checks, "area"),
        recorded(checks, "volume"),
        number(row["is_pass"], "is_pass") == 22,
        recalculate(row, "area", metadata),
        recalculate(row, "volume", metadata),
    )


def collect(root, start, end):
    daily = defaultdict(Counter)
    fallback = 0
    for path in sorted(root.glob("????-??-??/*/ai_result/manifest.json")):
        day = date.fromisoformat(path.parents[2].name)
        if not start <= day <= end:
            continue
        try:
            manifest, _ = load_manifest(path)
            if manifest["outcome"] == "fallback":
                fallback += sum(len(i["result_codes"]) for i in manifest["csv_results"])
                continue
            for item in manifest["csv_results"]:
                source, rows = read_processed(path, item)
                for line, row in enumerate(rows, 2):
                    try:
                        values = decisions(row, manifest.get("inspection_metadata", {}))
                    except (KeyError, ValueError, TypeError, AttributeError) as exc:
                        raise ValueError(f"{source}:{line}: {exc}") from exc
                    daily[day].update(zip(LABELS, values, strict=True))
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            OverflowError,
            csv.Error,
        ) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    return daily, fallback


def summary(period, counts):
    for label in LABELS:
        ok, ng, missing = (counts[label, flag] for flag in (True, False, None))
        total = ok + ng + missing
        yield [
            period,
            label,
            total,
            ok,
            ng,
            missing,
            f"{ok / total:.2%}",
            f"{ng / total:.2%}",
            f"{ok / (ok + ng):.2%}" if ok + ng else "",
            f"{ng / (ok + ng):.2%}" if ok + ng else "",
        ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup", type=Path)
    parser.add_argument("--start-date", type=date.fromisoformat, required=True)
    parser.add_argument("--end-date", type=date.fromisoformat, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)
    start, end = args.start_date, args.end_date
    if start > end:
        parser.error("起日不可晚於迄日")
    root = args.backup
    if root is None:
        config = json.loads(
            Path("config/ai_server.json").read_text(encoding="utf-8-sig")
        )
        root = Path(config["paths"]["backup_output_root"])
    root = root.expanduser()
    if not root.is_dir():
        parser.error(f"找不到備份目錄 {root}")
    try:
        daily, fallback = collect(root, start, end)
    except ValueError as exc:
        parser.error(str(exc))
    if not daily:
        parser.error(f"{root} 區間內無正常判定資料，排除保護性回傳 {fallback} 筆")
    total = Counter()
    for counts in daily.values():
        total.update(counts)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"judgement_{start}_{end}.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "期間",
                "項目",
                "總筆數",
                "OK",
                "NG",
                "未判定或無資料",
                "OK佔總數",
                "NG佔總數",
                "OK佔已判定",
                "NG佔已判定",
            ]
        )
        writer.writerows(summary(f"合計 {start} ~ {end}", total))
        for day, counts in sorted(daily.items()):
            writer.writerows(summary(day, counts))
    print(f"{path}（排除保護性回傳 {fallback} 筆）")


if __name__ == "__main__":
    main()
