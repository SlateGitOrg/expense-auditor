import re

import pytest

from expense_auditor.cli import main


def clean(text: str) -> str:
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    return re.sub(r"\s+", " ", text).strip()


def test_audit_command_prints_ranked_list_and_naive_count(capsys, seed17):
    ledger, result = seed17
    assert main(["audit", "--seed", "17", "--fdr", "0.05"]) == 0
    out = clean(capsys.readouterr().out)
    assert out.startswith("expense-auditor audit seed=17 fdr=0.05")
    for employee in result.flagged["employee_id"]:
        assert employee in out
    assert "planted employees flagged with their planted behaviour: 11 of 11" in out
    assert "clean employees flagged: 0 of 1189" in out
    assert re.search(r"would flag \d+ of 1189 clean employees", out)
    first = result.flagged.iloc[0]["employee_id"]
    assert out.index(first) < out.index(result.flagged.iloc[-1]["employee_id"])


def test_invalid_fdr_is_rejected(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["audit", "--fdr", "1.5"])
    assert exc.value.code == 2
    assert "--fdr must be between 0 and 1" in capsys.readouterr().err


def test_command_is_required(capsys):
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2
