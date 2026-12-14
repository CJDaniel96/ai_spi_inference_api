import csv
import json
from datetime import date

import pytest

from app.tools.judgement_statistics import collect, decisions, main


def test_component_limits_and_skipped_checks():
    limits = {"min_pct": 50, "max_pct": 150}
    rule = {"area": limits, "volume": limits}
    metadata = {
        "limit_source": "component_rules",
        "policy": {
            "component_rules": {
                "others": rule,
                "components": {"A": {**rule, "volume": {**limits, "max_pct": 149}}},
            }
        },
    }
    row = dict(
        component_name="A",
        insp_area="50",
        insp_vol="150",
        is_pass="23",
        ai_rule_checks='[{"rule":"yolo_obb","passed":false}]',
    )
    assert decisions(row, metadata) == (False, None, None, False, True, False)
    row["component_name"] = "B"
    assert decisions(row, metadata)[-1] is True
    row["ai_rule_checks"] = "[]"
    with pytest.raises(ValueError, match="yolo_obb"):
        decisions(row, metadata)


def test_range_report(tmp_path):
    for day in range(1, 5):
        folder = tmp_path / f"2026-11-0{day}" / "job" / "ai_result"
        folder.mkdir(parents=True)
        item = dict(source_csv="raw.csv", processed_csv="result.csv", result_codes=[23])
        data = dict(
            schema_version=1,
            job_id="job",
            created_at=1,
            csv_results=[item],
            outcome="fallback" if day == 4 else "normal",
        )
        (folder / "manifest.json").write_text(json.dumps(data))
        with (folder / "result.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["ai_rule_checks", "is_pass", "ai_failed_rule"])
            checks = [
                dict(rule="yolo_obb", passed=True),
                dict(rule="volume", passed=False),
                dict(rule="area", passed=day == 2),
            ]
            writer.writerow([json.dumps(checks), 23, "volume"])
    main(
        [
            "--backup",
            str(tmp_path),
            "--start-date",
            "2026-11-02",
            "--end-date",
            "2026-11-03",
            "--output",
            str(tmp_path),
        ]
    )
    with next(tmp_path.glob("*.csv")).open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 18
    assert rows[1]["總筆數"] == "2"
    assert rows[1]["OK佔總數"] == "50.00%"
    assert rows[2]["NG"] == "2"
    assert rows[4]["OK佔已判定"] == ""
    assert collect(tmp_path, date.min, date.max)[1] == 1
