from pathlib import Path

import pytest

from amazon_review_sentiment import publish


def test_source_manifest_excludes_private_outputs():
    root = Path(__file__).resolve().parents[2]
    sources = publish.source_files(root)
    assert ".github/workflows/ci.yml" in sources
    assert {"pyproject.toml", "uv.lock", "scripts/finish.sh"} <= set(sources)
    assert len(set(sources)) == len(sources)
    assert not any(name.startswith(("data/", "models/", ".venv/", "reports/")) for name in sources)


def test_test_counts_from_junit(tmp_path):
    path = tmp_path / "tests.xml"
    path.write_text("<testsuites><testsuite><testcase/><testcase><skipped/></testcase></testsuite></testsuites>")
    assert publish.check_tests(path) == {"passed": 1, "skipped": 1, "failed": 0}
    path.write_text("<testsuites><testsuite><testcase><failure/></testcase></testsuite></testsuites>")
    with pytest.raises(ValueError, match="did not pass"):
        publish.check_tests(path)


def test_only_allow_named_aggregate_outputs():
    assert len(publish.REPORTS) == len(set(publish.REPORTS))
    assert all(name.startswith("reports/") and Path(name).suffix in {".png", ".csv", ".json", ".pdf"}
               for name in publish.REPORTS)
    assert "reports/tables/reviews.csv" not in publish.REPORTS
