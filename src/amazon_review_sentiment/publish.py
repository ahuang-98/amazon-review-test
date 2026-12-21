"""Check run consistency and export only named source files and aggregate evidence."""
import argparse
import csv
import json
import re
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, f1_score

from . import report
from .sample import checksum, verify_exports

PDF = "Andrew_Huang_STAT5293_Final_Report.pdf"
BASENAME = "Andrew_Huang_GitHub"
FIGURES = ("category_scores", "confusion_matrices", "learning_curve", "rating_and_length", "yearly")
TABLES = ("bootstrap", "confusion", "counts", "learning_curve", "missingness", "rating_distribution",
          "split_counts", "split_support", "test_by_category", "test_by_length", "test_by_star",
          "test_overall", "validation", "yearly")
JSON_TABLES = ("experiment", "sample", "run_record")
REPORTS = ([f"reports/{PDF}"] + [f"reports/figures/{p}.png" for p in FIGURES] +
           [f"reports/tables/{p}.csv" for p in TABLES] +
           [f"reports/tables/{p}.json" for p in JSON_TABLES])


def check_tests(path):
    # Keep only totals. The raw JUnit log includes a host name and local paths.
    xml = ElementTree.parse(path)
    n = len(xml.findall(".//testcase"))
    failures = len(xml.findall(".//failure")) + len(xml.findall(".//error"))
    skipped = len(xml.findall(".//skipped"))
    if failures or n <= skipped:
        raise ValueError("The offline suite did not pass. Run bash scripts/finish.sh.")
    return {"passed": n-skipped, "failed": failures, "skipped": skipped}


def preflight(root):
    data = root / "data"
    tables = root / "reports/tables"
    meta = verify_exports(root)
    if meta["mode"] not in ("boto3", "manual") or meta["database"].lower() == "fixture":
        raise ValueError("Test fixtures cannot be published as results. Run Athena first.")
    sample = json.loads((tables / "sample.json").read_text())
    exp = json.loads((tables / "experiment.json").read_text())
    if (meta["sha256"]["reviews.csv"] != sample["reviews_sha256"] or
            checksum(data / "prepared.csv") != sample["prepared_sha256"] or
            sample["prepared_sha256"] != exp["prepared_sha256"]):
        raise ValueError("The export, split and model do not match. Restore the same run.")
    for key in ("database", "table", "region"):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", meta[key]) or re.search(r"\d{12,}", meta[key]):
            raise ValueError("Use non-identifying region and table names in the run record.")
    return meta


def verify_confusion(tables, overall):
    """Recompute the test scores from 25 counts per model, without private reviews."""
    matrices = pd.read_csv(tables / "confusion.csv")
    stars = pd.read_csv(tables / "test_by_star.csv")
    labels = np.arange(1, 6)
    bands = np.array([0, 0, 1, 2, 2])
    for row in overall.itertuples():
        cells = matrices[matrices.model == row.model].sort_values(["actual", "predicted"])
        actual, pred, weights = (cells[k].to_numpy() for k in ("actual", "predicted", "n"))
        if (not np.array_equal(actual, np.repeat(labels, 5))
                or not np.array_equal(pred, np.tile(labels, 5))
                or not np.issubdtype(weights.dtype, np.integer)
                or np.any(weights < 0) or weights.sum() != row.n):
            raise ValueError(f"Invalid confusion matrix for {row.model}")
        p, r, f, support = precision_recall_fscore_support(
            actual, pred, labels=labels, sample_weight=weights, zero_division=0)
        saved = stars[stars.model == row.model].sort_values("star_rating")
        if not np.array_equal(saved.star_rating, labels) or not np.allclose(
                saved[["precision", "recall", "f1", "support"]], np.column_stack((p, r, f, support)),
                rtol=0, atol=1e-9):
            raise ValueError(f"Inconsistent per-rating scores for {row.model}")
        metrics = {
            "accuracy": np.average(actual == pred, weights=weights),
            "macro_f1": f.mean(),
            "weighted_f1": np.average(f, weights=support),
            "mae": np.average(np.abs(actual - pred), weights=weights),
            "grouped_3_macro_f1": f1_score(bands[actual - 1], bands[pred - 1],
                                          labels=[0, 1, 2], average="macro",
                                          sample_weight=weights, zero_division=0),
        }
        for name, value in metrics.items():
            if not np.isclose(value, getattr(row, name), rtol=0, atol=1e-9):
                raise ValueError(f"Confusion counts disagree with {name} for {row.model}")


def verify_metrics(tables):
    counts = pd.read_csv(tables / "split_counts.csv")
    validation = pd.read_csv(tables / "validation.csv")
    overall = pd.read_csv(tables / "test_overall.csv")
    exp = json.loads((tables / "experiment.json").read_text())
    n = counts.test.sum()
    selected = validation.loc[validation.selected, "model"].tolist()
    if (selected != [exp["selected"]] or selected != [validation.loc[validation.macro_f1.idxmax(), "model"]]
            or not overall.n.eq(n).all()
            or not validation.n.eq(counts.validation.sum()).all()
            or set(overall.model) != set(exp["models"])):
        raise ValueError("The comparison tables disagree with the frozen experiment.")
    for name, col in (("test_by_star", "support"), ("test_by_category", "n"),
                      ("test_by_length", "n"), ("confusion", "n")):
        totals = pd.read_csv(tables / (name + ".csv")).groupby("model")[col].sum()
        if set(totals.index) != set(overall.model) or not totals.eq(n).all():
            raise ValueError(f"Inconsistent support in {name}.csv")
    verify_confusion(tables, overall)


def source_files(root):
    names = (root / "scripts/source_files.txt").read_text().splitlines()
    for name in names:
        path = root / name
        if (not path.is_file() or path.is_symlink() or path.resolve() != root.resolve() / name or
                Path(name).is_absolute() or ".." in Path(name).parts or
                name.split("/")[0] in ("data", "reports", "models", ".git", ".venv") or
                (path.suffix == ".csv" and name != "sample_reviews.csv")):
            raise ValueError(f"Unexpected or missing source file {name}")
        if path.suffix == ".ipynb":
            cells = json.loads(path.read_text())["cells"]
            if any(cell.get("outputs") for cell in cells):
                raise ValueError(f"Clear notebook outputs before export: {name}")
    return names


def archive(root: Path, output: Path):
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as z:
        for name in source_files(root) + REPORTS:
            p = root / name
            if p.is_symlink() or p.resolve() != root.resolve() / name or p.stat().st_size > 10_000_000:
                raise ValueError(f"Refusing to export {name}. Check path and size.")
            if name.startswith("reports/tables/") and p.suffix == ".csv":
                with p.open(newline="") as stream:
                    fields = next(csv.reader(stream))
                private = {"review_id", "customer_id", "product_id", "review_headline",
                           "review_body", "text", "review_date"}
                if private.intersection(fields):
                    raise ValueError(f"Row-level fields in {name}")
            z.write(p, f"{BASENAME}/{name}")
    with ZipFile(output) as z:
        if z.testzip() is not None:
            raise ValueError("Damaged archive")


def run(root):
    meta = preflight(root)
    checks = check_tests(root / "data/tests.xml")
    tables = root / "reports/tables"
    verify_metrics(tables)
    public = {k: meta[k] for k in ("created_utc", "database", "table", "region", "modulus",
                                    "mode", "queries", "source_type")}
    public["tests"] = checks
    (tables / "run_record.json").write_text(json.dumps(public, indent=2) + "\n")
    summary = report.write(root, meta, checks, root / "reports" / PDF)
    readme = root / "README.md"
    original = readme.read_text()
    a, b = "<!-- results -->", "<!-- end-results -->"
    if original.count(a) != 1 or original.count(b) != 1:
        raise ValueError("Restore the README results markers.")
    block = f"\n\n{summary}\n\n[Read the final PDF](reports/{PDF}) · [Tables](reports/tables) · [Figures](reports/figures)\n\n"
    readme.write_text(original.split(a)[0] + a + block + b + original.split(b)[1])
    temp = root / "data" / (BASENAME + ".zip")
    archive(root, temp)
    temp.replace(root / temp.name)
    print(summary)
    print(f"Open reports/{PDF}. Download {temp.name} from the project root.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--preflight", action="store_true")
    actions.add_argument("--check-results", action="store_true",
                         help="Check aggregate results only. No AWS or private inputs required.")
    args = parser.parse_args()
    if args.check_results:
        verify_metrics(Path.cwd() / "reports/tables")
        print("Validation selection, subgroup totals and confusion-based test scores agree.")
    else:
        (preflight if args.preflight else run)(Path.cwd())
