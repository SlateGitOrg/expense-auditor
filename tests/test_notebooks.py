import json
import os
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

from expense_auditor.applicability import category_applicability
from expense_auditor.evaluate import (
    ideal_benford_flag_rate,
    ledger_conformity,
    naive_rule,
    recovery,
)

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))


def test_three_notebooks_are_committed():
    assert [p.name for p in NOTEBOOKS] == [
        "01_which_employees_need_a_full_expense_audit.ipynb",
        "02_does_the_ledger_follow_benford_at_all.ipynb",
        "03_why_per_employee_benford_flags_the_wrong_people.ipynb",
    ]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_committed_notebooks_have_no_outputs(path):
    nb = nbformat.read(path, as_version=4)
    code = [c for c in nb.cells if c.cell_type == "code"]
    assert code
    for cell in code:
        assert cell.outputs == []
        assert cell.execution_count is None
    assert "summary" in code[-1].metadata.get("tags", [])


def run_notebook(path) -> dict:
    os.environ.setdefault("JUPYTER_PLATFORM_DIRS", "1")
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(
        nb, kernel_name="python3", timeout=120, resources={"metadata": {"path": str(ROOT)}}
    )
    client.execute()
    tagged = [c for c in nb.cells if "summary" in c.metadata.get("tags", [])]
    assert len(tagged) == 1 and tagged[0] is nb.cells[-1]
    streams = [o for o in tagged[0].outputs if o.output_type == "stream" and o.name == "stdout"]
    assert len(streams) == 1
    return json.loads(streams[0].text)


def expected_summary(name, seed17):
    ledger, result = seed17
    if name.startswith("01"):
        score = recovery(result, ledger.truth, len(ledger.employees))
        return {
            "seed": 17,
            "fdr": 0.05,
            "tests_run": len(result.tests),
            "rejected_tests": int(result.tests["rejected"].sum()),
            "employees_flagged": len(result.flagged),
            "planted_recovered": score["recovered"],
            "clean_flagged": score["clean_flagged"],
            "top_employee": result.flagged.iloc[0]["employee_id"],
        }
    if name.startswith("02"):
        report = ledger_conformity(ledger.claims, category_applicability(ledger.claims))
        return {"seed": 17, **json.loads(json.dumps(report))}
    score = naive_rule(ledger.claims, ledger.truth)
    ours = recovery(result, ledger.truth, len(ledger.employees))
    return {
        "seed": 17,
        "naive_clean_employees": score["clean_employees"],
        "naive_clean_flagged": score["clean_flagged"],
        "naive_low_volume_clean": score["clean_low_volume"],
        "naive_low_volume_flagged": score["clean_low_volume_flagged"],
        "naive_planted_flagged": score["planted_flagged"],
        "audit_clean_flagged": ours["clean_flagged"],
        "audit_planted_recovered": ours["recovered"],
        "ideal_flag_rate": {
            str(n): round(ideal_benford_flag_rate(n, trials=2000, seed=17), 4)
            for n in (10, 25, 50, 100, 200)
        },
    }


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_executes_headlessly_and_summary_matches_the_package(path, seed17):
    summary = run_notebook(path)
    assert summary == expected_summary(path.name, seed17)
