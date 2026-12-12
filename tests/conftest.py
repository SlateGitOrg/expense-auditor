import os

import pytest

os.environ.setdefault("JUPYTER_PLATFORM_DIRS", "1")

from expense_auditor.audit import audit_seed  # noqa: E402


@pytest.fixture(scope="session")
def seed17():
    """Ledger and audit result for the reference seed, computed once per session."""
    ledger, result = audit_seed(17, 0.05)
    return ledger, result
