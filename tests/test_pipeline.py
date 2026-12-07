"""End to end on the saved iShares files: holdings for December 4, 2026 and
NAVs from January 3, 2023 to the same day."""

import json
import math

import pytest

from ucits_monitor.cli import main
from ucits_monitor.engine import compare_regimes, run_limit_checks, run_var_checks
from ucits_monitor.models import INDEX_TRACKER, INDEX_TRACKER_EXCEPTIONAL, STANDARD
from ucits_monitor.report import result_frame, update_breach_log, write_outputs


def finding(result, rule, subject=None):
    matches = [f for f in result.findings if f.rule == rule and (subject is None or f.subject == subject)]
    assert len(matches) == 1, f"expected one {rule} finding for {subject}, got {len(matches)}"
    return matches[0]


# ---------------------------------------------------------------------------
# Diversification
# ---------------------------------------------------------------------------


def test_cndx_passes_even_as_a_standard_ucits(cndx_holdings):
    result = run_limit_checks(cndx_holdings, STANDARD)
    assert result.status == "ok"
    assert finding(result, "single_issuer", "APPLE").value == pytest.approx(0.0866)
    agg = finding(result, "aggregate_5_10_40")
    # Apple 8.66%, NVIDIA 5.74%, Microsoft 5.73% and Alphabet 2.87% + 2.67% = 5.54%: 25.67% in all
    assert agg.value == pytest.approx(0.2567)
    assert agg.note == "4 issuers above 5%"
    assert result.excluded.to_dict() == pytest.approx(
        {"Cash": 0.0014, "Cash Collateral and Margins": 0.0001, "Futures": 0.0, "Money Market": 0.0}
    )


def test_alphabets_two_share_classes_count_as_one_issuer(cndx_holdings):
    result = run_limit_checks(cndx_holdings, INDEX_TRACKER)
    assert result.exposures["ALPHABET INC"] == pytest.approx(0.0287 + 0.0267)
    assert len(result.exposures) == 100  # 101 lines of shares


def test_iuit_breaches_the_standard_limits(iuit_holdings):
    result = run_limit_checks(iuit_holdings, STANDARD)
    assert [(f.subject, f.status) for f in result.findings if f.status != "ok"] == [
        ("APPLE", "breach"), ("NVIDIA", "breach"), ("MICROSOFT", "breach"), ("issuers above 5%", "breach")
    ]
    # Apple 22.92% + NVIDIA 15.48% + Microsoft 15.47% + Broadcom 6.99%
    assert finding(result, "aggregate_5_10_40").value == pytest.approx(0.6086)


def test_iuit_needs_the_35_percent_exception(iuit_holdings):
    plain = run_limit_checks(iuit_holdings, INDEX_TRACKER)
    assert [f.subject for f in plain.findings if f.status == "breach"] == ["APPLE"]
    exceptional = run_limit_checks(iuit_holdings, INDEX_TRACKER_EXCEPTIONAL)
    assert exceptional.status == "ok"
    apple = finding(exceptional, "single_issuer", "APPLE")
    assert apple.limit == 0.35 and "35% exception" in apple.note
    assert finding(exceptional, "single_issuer", "NVIDIA").limit == 0.20


def test_compare_regimes(iuit_holdings, cndx_holdings):
    assert {r.regime.name: r.status for r in compare_regimes(iuit_holdings)} == {
        "standard": "breach", "index_tracker": "breach", "index_tracker_exceptional": "ok"
    }
    assert {r.status for r in compare_regimes(cndx_holdings)} == {"ok"}


def test_counterparties_from_a_file(cndx_holdings, counterparties):
    result = run_limit_checks(cndx_holdings, STANDARD, counterparties)
    assert finding(result, "otc_counterparty", "NORTHWIND MARKETS LTD").status == "breach"
    assert finding(result, "combined", "CORRIB BANK AG").value == pytest.approx(0.205)


# ---------------------------------------------------------------------------
# Global exposure and backtesting
# ---------------------------------------------------------------------------


def test_cndx_relative_var(cndx_returns, cndx_benchmark_returns):
    result = run_var_checks("CNDX", cndx_returns, cndx_benchmark_returns)
    assert result.approach == "relative"
    # The three worst days of the last 250: -6.35% (Nov 5), -5.60% (Nov 20), -4.7577% (Jun 5).
    # Historical VaR at 99% is the third worst, scaled by the square root of 20.
    assert result.var_1d == pytest.approx(0.047577, abs=1e-6)
    assert result.var_horizon == pytest.approx(0.047577 * math.sqrt(20), abs=1e-5)
    assert result.reference_var_horizon == pytest.approx(0.21289, abs=1e-5)
    assert result.finding.value == pytest.approx(0.9994, abs=1e-4)  # a tracker's VaR is its index's VaR
    assert result.finding.status == "ok"


def test_cndx_backtest(cndx_returns, cndx_benchmark_returns):
    bt = run_var_checks("CNDX", cndx_returns, cndx_benchmark_returns).backtest
    assert bt.observations == 250
    assert [d.date().isoformat() for d, h in bt.hits.items() if h] == [
        "2026-06-05", "2026-06-23", "2026-10-16", "2026-10-22", "2026-10-30", "2026-11-05", "2026-11-20"
    ]
    assert bt.zone == "yellow" and bt.notify
    assert bt.kupiec[1] == pytest.approx(0.0190, abs=1e-4)  # too many exceptions for a 99% model
    assert bt.independence[1] > 0.5  # but no sign that they come in runs


def test_cndx_absolute_var_would_breach(cndx_returns):
    result = run_var_checks("CNDX", cndx_returns, approach="absolute")
    assert result.var_horizon == pytest.approx(0.21277, abs=1e-5)
    assert result.finding.status == "breach"  # above 20% of NAV


def test_the_normal_model_is_lower(cndx_returns, cndx_benchmark_returns):
    historical = run_var_checks("CNDX", cndx_returns, cndx_benchmark_returns, method="historical")
    parametric = run_var_checks("CNDX", cndx_returns, cndx_benchmark_returns, method="parametric")
    assert parametric.var_horizon == pytest.approx(0.15427, abs=1e-5)
    assert parametric.var_horizon < historical.var_horizon  # fat tails in the last 250 days


def test_var_needs_enough_history(cndx_returns):
    with pytest.raises(ValueError):
        run_var_checks("CNDX", cndx_returns.iloc[:400])


# ---------------------------------------------------------------------------
# Outputs and the command line
# ---------------------------------------------------------------------------


def test_outputs(tmp_path, cndx_holdings, cndx_returns, cndx_benchmark_returns):
    limits = run_limit_checks(cndx_holdings, INDEX_TRACKER)
    var = run_var_checks("CNDX", cndx_returns, cndx_benchmark_returns, reference_name="NASDAQ 100 Index")
    paths = write_outputs(tmp_path, limits, var, title="iShares NASDAQ 100 UCITS ETF", source="Saved files.")
    page = paths["report"].read_text()
    assert "iShares NASDAQ 100 UCITS ETF" in page and "NAVs to Dec 4, 2026" in page and "Saved files." in page
    summary = json.loads(paths["summary"].read_text())
    assert summary["limits"]["largest_issuer"] == "APPLE"
    assert summary["var"]["exceptions"] == 7 and summary["var"]["zone"] == "yellow"
    assert summary["status"] == "breach"  # the backtest has to be reported

    frame = result_frame(limits, var)
    assert len(frame) == len(limits.findings) + 2
    log = update_breach_log(frame, paths["breach_log"])  # the same run, logged twice
    assert not log.duplicated(subset=["date", "fund", "regime", "rule", "subject"]).any()


def test_command_line_on_the_saved_files(tmp_path, capsys):
    assert main(["report", "--sample", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "iShares NASDAQ 100 UCITS ETF" in out and "7 exceptions in 250 days" in out
    assert (tmp_path / "CNDX_2026-12-04_report.html").exists()
    assert (tmp_path / "CNDX_2026-12-04_summary.json").exists()
    assert main(["report", "--sample", "--out", str(tmp_path), "--fail-on-breach"]) == 2


def test_command_line_for_the_second_fund(tmp_path, capsys):
    assert main(["limits", "--sample", "--fund", "IUIT", "--out", str(tmp_path)]) == 0
    assert "Largest issuer: APPLE 22.92%" in capsys.readouterr().out


def test_command_line_compare(capsys):
    assert main(["compare", "--sample", "--fund", "IUIT"]) == 0
    assert "Index-tracking UCITS, 35% exception" in capsys.readouterr().out


def test_command_line_unknown_fund(capsys):
    assert main(["report", "--fund", "XXXX"]) == 1
    assert "not in config/funds.json" in capsys.readouterr().err


def test_command_line_needs_inputs(capsys):
    assert main(["report"]) == 1
