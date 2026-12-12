"""Command line: ``expense-auditor audit --seed 17 --fdr 0.05``."""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from .audit import AuditResult, audit_seed
from .evaluate import naive_rule, recovery


def _format_p(p: float) -> str:
    return f"{p:.1e}"


def describe_flag(test: pd.Series) -> str:
    """One flag as text: the behaviour, observed vs expected, and the adjusted p-value."""
    b = test["behaviour"]
    if b == "digit":
        body = f"chi2 {test['observed']:.1f} vs {test['expected']:.0f} df"
    elif b == "repeat":
        body = f"{test['observed']:.0f} identical vs {test['expected']:.1f}"
    else:
        body = f"{test['observed']:.0f} vs {test['expected']:.1f}"
    return f"{b} {body} (q={_format_p(test['p_adjusted'])})"


def render_audit(result: AuditResult) -> str:
    """The ranked audit list as plain text."""
    lines = [
        f"expense-auditor audit  seed={result.seed}  fdr={result.fdr}",
        f"tests run: {len(result.tests)}  rejected: {int(result.tests['rejected'].sum())}  "
        f"employees flagged: {len(result.flagged)}",
        "",
        f"{'#':>2}  {'employee':<8} {'claims':>6}  {'exposure':>10}  flags",
    ]
    rejected = result.tests[result.tests["rejected"]]
    for row in result.flagged.itertuples():
        mine = rejected[rejected["employee_id"] == row.employee_id]
        flags = []
        for behaviour in row.behaviours:
            flags.append(describe_flag(mine[mine["behaviour"] == behaviour].iloc[0]))
        lines.append(
            f"{row.rank:>2}  {row.employee_id:<8} {row.n_claims:>6}  ${row.exposure:>9,.2f}  "
            + "; ".join(flags)
        )
    return "\n".join(lines)


def run_audit_command(seed: int, fdr: float) -> str:
    ledger, result = audit_seed(seed, fdr)
    truth = recovery(result, ledger.truth, len(ledger.employees))
    naive = naive_rule(ledger.claims, ledger.truth)
    out = [render_audit(result), ""]
    out.append(
        f"planted employees flagged with their planted behaviour: "
        f"{truth['recovered']} of {truth['planted']}; clean employees flagged: "
        f"{truth['clean_flagged']} of {truth['clean_total']}"
    )
    out.append(
        f"naive per-employee Benford rule (first-digit MAD > 0.015) would flag "
        f"{naive['clean_flagged']} of {naive['clean_employees']} clean employees"
    )
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="expense-auditor", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("audit", help="simulate a ledger and print the ranked audit list")
    audit.add_argument("--seed", type=int, default=17)
    audit.add_argument("--fdr", type=float, default=0.05)
    args = parser.parse_args(argv)
    if not 0.0 < args.fdr < 1.0:
        parser.error("--fdr must be between 0 and 1")
    print(run_audit_command(args.seed, args.fdr))
    return 0


if __name__ == "__main__":
    sys.exit(main())
