import json

from app.tools.manifest_statistics import aggregate, collect, main


def save(root, name, outcome="normal", codes=None, counts=None, **extra):
    path = root / name / "ai_result" / "manifest.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "job_id": name,
                "outcome": outcome,
                "created_at": 1794844800,
                "counts": counts or {},
                "csv_results": [{"source_csv": "a.csv", "result_codes": codes or [23]}],
                **extra,
            }
        )
    )
    return path


def test_normal_and_protection_are_separate(tmp_path):
    save(tmp_path, "a", codes=[22, 23, 23], counts={"low volume": 1})
    save(tmp_path, "b", outcome="fallback", reason="required_model_timeout")
    rows, reasons, errors = collect(tmp_path)
    assert not errors
    all_rows, normal, fallback = aggregate(rows)
    assert (all_rows["ok_count"], all_rows["ng_count"]) == (1, 3)
    assert normal["ng_rate_pct"] == 66.6667
    assert fallback["ng_count"] == 1
    assert reasons == {
        ("normal", "low volume"): 1,
        ("normal", "unspecified_ng"): 1,
        ("fallback", "required_model_timeout"): 1,
    }


def test_invalid_files_do_not_pollute_totals(tmp_path):
    save(tmp_path, "bad-count", counts={"fail_count": 3})
    save(tmp_path, "bad-code", codes=[99])
    path = save(tmp_path, "broken")
    path.write_text("{")
    save(tmp_path, "valid", codes=[22])
    rows, _, errors = collect(tmp_path)
    assert len(errors) == 3
    assert aggregate(rows)[0]["total_count"] == 1


def test_date_filter_and_cli(tmp_path):
    root = tmp_path / "backup"
    path = save(root, "a", codes=[22, 23])
    rows, _, _ = collect(path)
    day = rows[0]["date"]
    assert len(collect(root, day, day)[0]) == 1
    assert not collect(root, "2099-01-01")[0]
    output = tmp_path / "reports"
    assert main([str(root), "--output", str(output)]) == 0
    assert len(list(output.glob("*.csv"))) == 6
    assert (output / "summary.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    assert main([str(root), "--output", str(output), "--start-date", "2099-01-01"]) == 1


def test_categories_split_combined_defects_and_exclude_fallback():
    from app.tools.manifest_statistics import category_rows

    reasons = {
        ("normal", "Bridge,Foreign_object"): 2,
        ("normal", "Bridge"): 1,
        ("normal", "low volume"): 1,
        ("normal", "Foreign_Object,Foreign_object"): 1,
        ("fallback", "required_model_timeout"): 10,
    }
    rows = {row["category"]: row for row in category_rows(reasons, 5)}
    assert rows["Bridge"]["ng_count"] == 3
    assert rows["Foreign_object"]["ng_count"] == 3
    assert rows["Bridge"]["pct_of_normal_ng"] == 60
    assert rows["low volume"]["category_zh"] == "體積過低"
    assert "required_model_timeout" not in rows
    assert category_rows({}, 0) == []
