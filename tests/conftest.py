import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arcp.data import generate_ledger, observe  # noqa: E402

AS_OF = "2026-12-22"


@pytest.fixture(scope="session")
def full():
    return generate_ledger(n_customers=80, seed=7)


@pytest.fixture(scope="session")
def obs(full):
    return observe(full, AS_OF)


@pytest.fixture(scope="session")
def result(obs):
    from arcp.pipeline import run
    return run(obs, AS_OF, seed=0)


@pytest.fixture(scope="session")
def bt(full):
    from arcp.pipeline import backtest
    from arcp.worklist import Capacity
    # tight capacity (10 calls) so ordering matters on the small test ledger
    return backtest(full, AS_OF, cap=Capacity(collectors=1, minutes_per_collector=150), n_random=20, seed=0)
