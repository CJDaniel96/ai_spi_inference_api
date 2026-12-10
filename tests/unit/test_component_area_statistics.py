"""Area what-if counts use all selected CSV rows and exact decimal boundaries."""

import csv
import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest

from app.tools.component_area_statistics import collect, csv_files, main, summary_rows


def row(component="U0500", area="100", appearance=True, **changes):
    return {
        "component_name": component,
        "insp_area": area,
        "img_name": "example.jpg",
        "is_pass": "22",
        "ai_rule_checks": json.dumps([{"rule": "yolo_obb", "passed": appearance}]),
        **changes,
    }


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def test_threshold_40_160_includes_boundaries_and_counts_both_directions(tmp_path):
    source = save(
        tmp_path / "exported/a.csv",
        [
            row(area="39.999"),
            row(area="40"),
            row(area="160"),
            row(area="160.001"),
            row("U0900", "10"),
            row("U0900", "55"),
            row("U09000", "1"),
        ],
    )
    low, high = Decimal(40), Decimal(160)
    counts, details, errors = collect([source], ["U0500", "U0900"], low, high)
    assert not errors
    report = list(summary_rows(counts, details, low, high))
    first, second = report
    assert (first["total_count"], first["ok_count"], first["ng_count"]) == (4, 2, 2)
    assert (first["low_ng_count"], first["high_ng_count"]) == (1, 1)
    assert first["ok_rate_pct"] == 50
    assert (first["min_area"], first["max_area"], first["mean_area"]) == (
        "39.999",
        "160.001",
        "100",
    )
    assert (second["total_count"], second["ok_count"], second["ng_count"]) == (2, 1, 1)
    assert details[0]["insp_area"] == "39.999"
    assert details[0]["csv_row"] == 2


def test_higher_lower_limit_reclassifies_10_to_under_40(tmp_path):
    source = save(
        tmp_path / "exported/a.csv",
        [
            row(area="10"),
            row(area="30"),
            row(area="39.999"),
            row(area="40"),
        ],
    )
    before = collect([source], ["U0500"], Decimal(10), Decimal(160))[0]["U0500"]
    after = collect([source], ["U0500"], Decimal(40), Decimal(160))[0]["U0500"]
    assert (before["ok_count"], before["ng_count"]) == (4, 0)
    assert (after["ok_count"], after["ng_count"]) == (1, 3)


def test_appearance_filter_uses_audit_not_final_is_pass(tmp_path):
    source = save(
        tmp_path / "exported/a.csv",
        [
            row(area="30", is_pass="23"),  # Appearance OK, final NG due to volume.
            row(area="100", is_pass="23", appearance=False),
            row(area="40", is_pass="22"),
        ],
    )
    low, high = Decimal(40), Decimal(160)
    all_counts = collect([source], ["U0500"], low, high)[0]["U0500"]
    counts, details, errors = collect(
        [source], ["U0500"], low, high, appearance_only=True
    )
    assert not errors
    assert all_counts["total_count"] == 3
    assert counts["U0500"]["excluded_ai_ng_count"] == 1
    assert (counts["U0500"]["total_count"], counts["U0500"]["ng_count"]) == (2, 1)
    assert details[0]["original_is_pass"] == "23"
    assert (
        list(summary_rows(counts, details, low, high, appearance_only=True))[0]["scope"]
        == "appearance_ok"
    )


@pytest.mark.parametrize(
    "audit", ["", "[]", "{}", '[{"rule":"yolo_obb","passed":"true"}]']
)
def test_missing_or_invalid_appearance_is_reported_not_assumed_ok(tmp_path, audit):
    source = save(tmp_path / "exported/a.csv", [row(ai_rule_checks=audit)])
    counts, details, errors = collect(
        [source], ["U0500"], Decimal(40), Decimal(160), appearance_only=True
    )
    assert not details
    assert len(errors) == 1
    assert counts["U0500"]["invalid_count"] == 1
    assert counts["U0500"]["ok_count"] == 0


@pytest.mark.parametrize("area", ["", "NaN", "Infinity", "invalid"])
def test_invalid_values_do_not_become_ok_or_ng(tmp_path, area):
    source = save(tmp_path / "exported/a.csv", [row(area=area), row(area="40")])
    counts, details, errors = collect([source], ["U0500"], Decimal(40), Decimal(160))
    assert counts["U0500"]["matched_count"] == 2
    assert counts["U0500"]["invalid_count"] == 1
    assert counts["U0500"]["total_count"] == 1
    assert counts["U0500"]["ok_count"] == 1
    assert len(details) == len(errors) == 1


def test_backup_discovery_reads_exported_only_and_uppercase_csv(tmp_path):
    source = save(tmp_path / "2026-11-13/job/ai_result/exported/a.CSV", [row()])
    save(tmp_path / "2026-11-13/job/a.csv", [row()])
    save(tmp_path / "2026-11-13/job/ai_result/processed/a.csv", [row()])
    save(tmp_path / "2026-11-13/job/ai_result/returned/a.csv", [row()])
    assert csv_files(tmp_path) == [source]
    assert csv_files(source.parent) == [source]
    assert csv_files(source) == [source]


def test_empty_exported_directory_does_not_fall_back_to_raw_csv(tmp_path):
    (tmp_path / "ai_result/exported").mkdir(parents=True)
    save(tmp_path / "a.csv", [row()])
    assert not csv_files(tmp_path)


def test_flat_directory_supports_copied_exported_files(tmp_path):
    first = save(tmp_path / "a.csv", [row()])
    second = save(tmp_path / "b.CSV", [row()])
    assert csv_files(tmp_path) == [first, second]


@pytest.mark.parametrize(
    "contents",
    [
        "component_name,component_name,insp_area\nU0500,U0500,40\n",
        "component_name,value\nU0500,40\n",
        "component_name,insp_area\nU0500,40,extra\n",
    ],
)
def test_malformed_csv_is_reported_and_skipped(tmp_path, contents):
    source = tmp_path / "bad.csv"
    source.write_text(contents)
    counts, details, errors = collect([source], ["U0500"], Decimal(40), Decimal(160))
    assert not details and not counts["U0500"]["total_count"]
    assert len(errors) == 1


def test_cli_outputs_counts_values_errors_and_preserves_source(tmp_path):
    source = save(
        tmp_path / "input/a.csv",
        [
            row(" U0500 ", "39.999"),
            row(area="40"),
            row("U0900", "160"),
        ],
    )
    before = source.read_bytes()
    output = tmp_path / "reports"
    args = [
        str(source),
        "--component",
        "U0500",
        "U0900",
        "U0500",
        "--low",
        "40",
        "--high",
        "160",
        "--output",
        str(output),
    ]
    assert main(args) == 0
    summary = read(output / "component_area_summary.csv")
    assert len(summary) == 2
    assert summary[0]["ng_count"] == "1"
    assert summary[0]["scope"] == "all"
    assert summary[1]["ok_count"] == "1"
    assert len(read(output / "component_area_details.csv")) == 3
    assert not read(output / "component_area_errors.csv")
    assert (
        (output / "component_area_summary.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    )
    assert source.read_bytes() == before


def test_cli_handles_large_detection_fields(tmp_path):
    source = save(tmp_path / "input/a.csv", [row(obb_raw_detections="x" * 200_000)])
    assert (
        main(
            [
                str(source),
                "--component",
                "U0500",
                "--low",
                "40",
                "--high",
                "160",
                "--output",
                str(tmp_path / "reports"),
            ]
        )
        == 0
    )


def test_cli_missing_component_or_invalid_row_signals_incomplete_report(tmp_path):
    source = save(tmp_path / "input/a.csv", [row(area="")])
    output = tmp_path / "reports"
    args = [
        str(source),
        "--component",
        "U0500",
        "U0900",
        "--low",
        "40",
        "--high",
        "160",
        "--output",
        str(output),
    ]
    assert main(args) == 1
    summary = read(output / "component_area_summary.csv")
    assert summary[0]["invalid_count"] == "1"
    assert summary[1]["total_count"] == "0"
    assert summary[1]["ok_rate_pct"] == ""
    assert len(read(output / "component_area_errors.csv")) == 1


@pytest.mark.parametrize(
    "options",
    [
        ["--low", "160", "--high", "40"],
        ["--low", "NaN", "--high", "160"],
        ["--low", "-1", "--high", "160"],
        ["--low", "40", "--high", "Infinity"],
    ],
)
def test_cli_rejects_invalid_thresholds(tmp_path, options):
    with pytest.raises(SystemExit) as exc:
        main([str(tmp_path), "--component", "U0500", *options])
    assert exc.value.code == 2


def test_cli_rejects_output_inside_input(tmp_path):
    source = save(tmp_path / "input/a.csv", [row()])
    with pytest.raises(SystemExit) as exc:
        main(
            [
                str(source.parent),
                "--component",
                "U0500",
                "--low",
                "40",
                "--high",
                "160",
                "--output",
                str(source.parent / "reports"),
            ]
        )
    assert exc.value.code == 2


def test_help_is_available(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "--appearance-ok-only" in capsys.readouterr().out


def test_standalone_copy_needs_only_standard_library(tmp_path):
    original = (
        Path(__file__).resolve().parents[2] / "app/tools/component_area_statistics.py"
    )
    script = tmp_path / "component_area_statistics.py"
    script.write_bytes(original.read_bytes())
    source = save(tmp_path / "input/a.csv", [row(area="35"), row(area="40")])
    output = tmp_path / "reports"
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            str(script),
            str(source.parent),
            "--component",
            "U0500",
            "--low",
            "40",
            "--high",
            "160",
            "--output",
            str(output),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert read(output / "component_area_summary.csv")[0]["ng_count"] == "1"
