"""The iShares holdings feed, the fund data file's address and the downloads.
The feeds in tests/fixtures are real ones for December 17, 2026, cut to six
holdings each. Nothing here goes online."""

import datetime as dt
import json
import math

import pandas as pd
import pytest
import requests

from conftest import FIXTURES
from ucits_monitor import data
from ucits_monitor.data import (
    Fund,
    document_url,
    download_fund_file,
    download_holdings,
    feed_date,
    feed_url,
    fund_file_url,
    holdings_csv,
    holdings_url,
    load_holdings,
    parse_holdings,
    sample_holdings_path,
    site_params,
)

CNDX = Fund("CNDX", "iShares NASDAQ 100 UCITS ETF", "253741", "ishares-nasdaq-100-ucits-etf", "index_tracker",
            "iShares-Nasdaq-100-UCITS-ETF-USD-Acc_fund", file_ticker="CSNDX")
IUIT = Fund("IUIT", "iShares S&P 500 Information Technology Sector UCITS ETF", "280510",
            "ishares-sp-500-information-technology-sector-ucits-etf", "index_tracker_exceptional",
            "iShares-SP-500-Information-Technology-Sector-UCITS-ETF-USD_fund", site="ch/professionals/en")
PAGE = b'<!doctype html>\n<html lang="en-CH">\n  <head>'


def feed(ticker):
    return json.loads((FIXTURES / f"{ticker}_feed.json").read_text(encoding="utf-8"))


def serve(answers):
    """A stand-in for _http_get: each URL's answer, or an error for any other."""

    def get(url, attempts=3, pause=10.0):
        if url not in answers:
            raise requests.HTTPError(f"404 for {url}")
        return answers[url]

    return get


class Reply:
    def __init__(self, status=200, body=b""):
        self.status_code = status
        self.content = body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error")


def test_the_feed_and_download_addresses():
    assert site_params(CNDX) == {"target_site": "ishares-ch", "locale": "en_CH", "user_type": "individual"}
    assert site_params(IUIT)["user_type"] == "institutional"
    assert "component=holdings.all" in feed_url(CNDX) and "portfolioId=253741" in feed_url(CNDX)
    assert "component=fundDownloadV2" in document_url(IUIT) and "userType=institutional" in document_url(IUIT)
    with pytest.raises(ValueError):
        site_params(Fund("X", "X", "1", "x", "standard", "x", site="ch"))


def test_feed_dates():
    assert feed_date(20261217) == "17/Dec/2026"
    for bad in (None, "2026-12-17", 20261317):
        with pytest.raises(ValueError):
            feed_date(bad)


def test_the_feed_reads_like_the_holdings_file():
    as_of, frame = parse_holdings(holdings_csv(feed("CNDX")))
    assert as_of == dt.date(2026, 12, 17)
    assert list(frame["ticker"]) == ["AAPL", "NVDA", "MSFT", "AMZN", "MU", "AMD"]
    apple = frame.iloc[0]
    assert (apple["weight"], apple["quantity"], apple["price"], apple["market_value"]) == pytest.approx((0.0807687, 7_891_066, 328.73, 2_594_030_126.18))
    assert "type" in frame.columns
    _, frame = parse_holdings(holdings_csv(feed("IUIT")))
    assert "type" not in frame.columns  # IUIT's feed has no Type field
    assert frame["weight"].iloc[0] == pytest.approx(0.2131824)


def test_a_feed_without_holdings_raises():
    with pytest.raises(ValueError, match="no holdings table"):
        holdings_csv({"componentsByNameMap": {}})


def test_the_holdings_come_from_the_feed(monkeypatch):
    monkeypatch.setattr(data, "_http_get", serve({feed_url(CNDX): json.dumps(feed("CNDX")).encode()}))
    as_of, frame = parse_holdings(download_holdings(CNDX).decode("utf-8-sig"))
    assert as_of == dt.date(2026, 12, 17) and len(frame) == 6


def test_the_holdings_fall_back_to_the_csv_link(monkeypatch):
    saved = sample_holdings_path("CNDX").read_bytes()
    monkeypatch.setattr(data, "_http_get", serve({feed_url(CNDX): PAGE, holdings_url(CNDX): saved}))
    assert download_holdings(CNDX) == saved


def test_no_usable_holdings_says_what_each_source_sent(monkeypatch):
    monkeypatch.setattr(data, "_http_get", serve({feed_url(CNDX): PAGE, holdings_url(CNDX): PAGE}))
    with pytest.raises(ValueError) as caught:
        download_holdings(CNDX)
    message = str(caught.value)
    assert "for CNDX" in message
    assert "the holdings feed: sent something other than JSON" in message
    assert "the CSV link: Could not find the holdings table header" in message


def test_the_fund_file_comes_from_the_download_address_or_the_old_link(monkeypatch):
    xls = (FIXTURES / "CNDX_fund.xls").read_bytes()
    monkeypatch.setattr(data, "_http_get", serve({document_url(CNDX): xls}))
    assert download_fund_file(CNDX) == xls
    monkeypatch.setattr(data, "_http_get", serve({document_url(CNDX): PAGE, fund_file_url(CNDX): xls}))
    assert download_fund_file(CNDX) == xls
    monkeypatch.setattr(data, "_http_get", serve({}))
    with pytest.raises(ValueError, match="no usable fund data file for CNDX"):
        download_fund_file(CNDX)


def test_a_good_download_is_cached_and_reused(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(data, "_http_get", serve({feed_url(CNDX): json.dumps(feed("CNDX")).encode()}))
    first = load_holdings(CNDX)
    monkeypatch.setattr(data, "_http_get", serve({}))
    again = load_holdings(CNDX)
    assert first.as_of == again.as_of == dt.date(2026, 12, 17)
    assert len(list(tmp_path.glob("CNDX_holdings_*.csv"))) == 1


def test_a_busy_server_is_asked_again(monkeypatch):
    replies = [Reply(503), Reply(502), Reply(body=b"ok")]
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: replies.pop(0))
    assert data._http_get("https://example.org", attempts=3, pause=0) == b"ok"


def test_a_timeout_is_tried_again_then_raised(monkeypatch):
    calls = []

    def slow(*args, **kwargs):
        calls.append(1)
        raise requests.Timeout("read timed out")

    monkeypatch.setattr(requests, "get", slow)
    with pytest.raises(requests.Timeout):
        data._http_get("https://example.org", attempts=3, pause=0)
    assert len(calls) == 3


def test_a_wrong_answer_is_not_asked_again(monkeypatch):
    calls = []

    def missing(*args, **kwargs):
        calls.append(1)
        return Reply(404)

    monkeypatch.setattr(requests, "get", missing)
    with pytest.raises(requests.HTTPError):
        data._http_get("https://example.org", attempts=3, pause=0)
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# The fund data file in the layout iShares has used since December 2026
# ---------------------------------------------------------------------------


def test_the_new_fund_file_layout_gives_the_same_history():
    from ucits_monitor.data import benchmark_returns, fund_returns, parse_fund_file

    fund_file = parse_fund_file((FIXTURES / "IUIT_fund_2026.xls").read_text(encoding="utf-8"))
    history = fund_file.history
    assert history.index[0] == pd.Timestamp("2026-09-28") and history.index[-1] == pd.Timestamp("2026-12-17")
    assert len(history) == 12
    assert history.loc["2026-09-30", "nav"] == 53.64  # "30/Sept/2026" in the file
    assert history.loc["2026-12-16", "benchmark_index"] == 85_084.27
    assert history.loc["2026-12-16", "fund_index"] == 85_168.85
    assert math.isnan(history.loc["2026-12-17", "benchmark_index"])  # the growth series ends a day earlier
    assert len(fund_returns(history)) == 11
    assert list(benchmark_returns(history).index.strftime("%Y-%m-%d")) == ["2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15", "2026-12-16"]
    assert fund_file.overview["Administrator"] == "State Street Fund Services (Ireland) Limited"
    assert fund_file.history_rows[0] == ["As Of", "NAV per Share", "Share Class Return Series", "Benchmark Return Series"]


def test_the_old_fund_file_layout_still_reads():
    from ucits_monitor.data import parse_fund_file

    old = parse_fund_file((FIXTURES / "CNDX_fund.xls").read_text(encoding="utf-8-sig"))
    assert len(old.history) > 0 and "nav" in old.history.columns


def test_a_fund_file_without_a_nav_history_raises():
    from ucits_monitor.data import parse_fund_file

    text = (FIXTURES / "IUIT_fund_2026.xls").read_text(encoding="utf-8").replace('ss:Name="Historical NAVs"', 'ss:Name="Prices"')
    with pytest.raises(ValueError, match="no Historical or Historical NAVs sheet"):
        parse_fund_file(text)


def test_the_new_layout_downloads(monkeypatch):
    xls = (FIXTURES / "IUIT_fund_2026.xls").read_bytes()
    monkeypatch.setattr(data, "_http_get", serve({document_url(IUIT): xls}))
    assert download_fund_file(IUIT) == xls
