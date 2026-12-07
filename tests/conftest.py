"""Shared test fixtures.

The tests run straight from a checkout: the line below puts src/ on the path,
so `pytest` works before or after `pip install -e .`.

The fund fixtures are the files saved in data/samples: each fund's holdings
for December 4, 2026 and its NAV history from January 3, 2023 to the same
day, as iShares published them.
"""

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from ucits_monitor.data import (  # noqa: E402
    benchmark_returns,
    fund_returns,
    read_counterparties,
    read_history_file,
    read_holdings_file,
    sample_history_path,
    sample_holdings_path,
)

FIXTURES = pathlib.Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def cndx_holdings():
    return read_holdings_file(sample_holdings_path("CNDX"), fund="CNDX")


@pytest.fixture(scope="session")
def iuit_holdings():
    return read_holdings_file(sample_holdings_path("IUIT"), fund="IUIT")


@pytest.fixture(scope="session")
def cndx_history():
    return read_history_file(sample_history_path("CNDX"))


@pytest.fixture(scope="session")
def iuit_history():
    return read_history_file(sample_history_path("IUIT"))


@pytest.fixture(scope="session")
def cndx_returns(cndx_history):
    return fund_returns(cndx_history)


@pytest.fixture(scope="session")
def cndx_benchmark_returns(cndx_history):
    return benchmark_returns(cndx_history)


@pytest.fixture
def counterparties():
    """Made-up deposits and OTC exposures for testing the counterparty rules."""
    return read_counterparties(FIXTURES / "counterparties.csv")
