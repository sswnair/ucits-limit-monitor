"""Parsing holdings, fund files, NAV histories, prices and counterparties;
issuer names; the shared models."""

import datetime as dt
import json
import math

import pandas as pd
import pytest

from conftest import FIXTURES
from ucits_monitor.data import (
    Fund,
    benchmark_returns,
    fund_file_url,
    fund_returns,
    history_csv,
    holdings_url,
    load_funds,
    parse_fund_file,
    parse_history_rows,
    parse_holdings,
    parse_prices,
    parse_spreadsheet_xml,
    read_history_file,
    read_holdings_file,
    sample_holdings_path,
    simple_returns,
)
from ucits_monitor.issuers import issuer_key
from ucits_monitor.models import REGIMES, Finding

ISHARES_STYLE = (
    "\ufeffExample Equity UCITS ETF\n"
    'Fund Holdings as of,"16/Oct/2026"\n'
    'Inception Date,"26/Jan/2010"\n'
    "\xa0\n"
    "Ticker,Name,Sector,Asset Class,Market Value,Weight (%),Notional Value,Shares,Price,Location,Exchange,Market Currency\n"
    '"NVDA","NVIDIA CORP","Information Technology","Equity","1,234,567.00","9.10","1,234,567.00","6,768.00","182.40","United States","NASDAQ","USD"\n'
    '"GOOGL","ALPHABET INC CLASS A","Communication","Equity","500,000.00","2.60","500,000.00","1,990.00","251.20","United States","NASDAQ","USD"\n'
    '"GOOG","ALPHABET INC CLASS C","Communication","Equity","480,000.00","2.50","480,000.00","1,905.00","252.00","United States","NASDAQ","USD"\n'
    '"USD","USD CASH","Cash and/or Derivatives","Cash","30,000.00","0.30","30,000.00","30,000.00","100.00","United States","-","USD"\n'
    "\xa0\n"
    '"Holdings are subject to change."\n'
)


def test_parse_ishares_style_csv():
    as_of, frame = parse_holdings(ISHARES_STYLE)
    assert as_of == dt.date(2026, 10, 16)
    assert len(frame) == 4
    assert list(frame["weight"]) == pytest.approx([0.091, 0.026, 0.025, 0.003])
    assert list(frame["issuer"]) == ["NVIDIA CORP", "ALPHABET INC", "ALPHABET INC", "USD CASH"]
    assert list(frame["asset_class"]) == ["Equity", "Equity", "Equity", "Cash"]
    assert frame.loc[0, "market_value"] == pytest.approx(1_234_567.0)


SWISS_SITE_STYLE = (
    'Fund Holdings as of,"16/Oct/2026"\n'
    " \n"
    "Ticker,Name,Type,Sector,Asset Class,Market Value,Weight (%),Notional Value,Shares,Price,Location,Exchange,Market Currency\n"
    '"NVDA","NVIDIA","EQUITY","Information Technology","Equity","2\u2019502\u2019248\u2019448.63","8.16","2\u2019502\u2019248\u2019448.63","13\u2019500\u2019000.00","185.35","United States","NASDAQ","USD"\n'
    '"GOOGL","ALPHABET CLASS A","EQUITY","Communication","Equity","969\u2019737\u2019384.52","3.16","969\u2019737\u2019384.52","3\u2019860\u2019000.00","251.20","United States","NASDAQ","USD"\n'
    '"GOOG","ALPHABET CLASS C","EQUITY","Communication","Equity","902\u2019731\u2019814.95","2.94","902\u2019731\u2019814.95","3\u2019580\u2019000.00","252.00","United States","NASDAQ","USD"\n'
    '"EUR","EUR CASH","CASH","Cash and/or Derivatives","Cash","92\u2019994.35","0.00","92\u2019994.35","82\u2019640.00","112.53","European Union","-","EUR"\n'
)


def test_parse_swiss_site_csv():
    as_of, frame = parse_holdings(SWISS_SITE_STYLE)
    assert as_of == dt.date(2026, 10, 16)
    assert list(frame["weight"]) == pytest.approx([0.0816, 0.0316, 0.0294, 0.0])
    assert frame.loc[0, "market_value"] == pytest.approx(2_502_248_448.63)
    assert list(frame["issuer"]) == ["NVIDIA", "ALPHABET INC", "ALPHABET INC", "EUR CASH"]


def test_parse_us_style_date():
    as_of, _ = parse_holdings(ISHARES_STYLE.replace('"16/Oct/2026"', '"Oct 16, 2026"'))
    assert as_of == dt.date(2026, 10, 16)


def test_no_table_raises():
    with pytest.raises(ValueError):
        parse_holdings("just some text\nwith no holdings table\n")


def test_no_weight_column_raises():
    with pytest.raises(ValueError):
        parse_holdings("Ticker,Name,Asset Class\nAAPL,APPLE INC,Equity\n")


def test_the_saved_cndx_holdings(cndx_holdings):
    assert cndx_holdings.as_of == dt.date(2026, 12, 4)
    frame = cndx_holdings.frame
    assert len(frame) == 108
    assert frame["asset_class"].value_counts().to_dict() == {
        "Equity": 101, "Cash": 4, "Cash Collateral and Margins": 1, "Money Market": 1, "Futures": 1
    }
    assert frame.loc[0, "name"] == "APPLE" and frame.loc[0, "weight"] == pytest.approx(0.0866)


@pytest.mark.parametrize("ticker", ["CNDX", "IUIT"])
def test_weights_are_market_value_over_the_total(ticker):
    # iShares rounds each weight to 0.01%, so it can be up to 0.005% from the exact share.
    frame = read_holdings_file(sample_holdings_path(ticker)).frame
    exact = frame["market_value"] / frame["market_value"].sum()
    assert (frame["weight"] - exact).abs().max() <= 0.00005 + 1e-12


def test_the_saved_iuit_holdings(iuit_holdings):
    assert iuit_holdings.as_of == dt.date(2026, 12, 4)
    assert iuit_holdings.frame.loc[0, "weight"] == pytest.approx(0.2292)


@pytest.mark.parametrize(
    "name, ticker, key",
    [
        ("ALPHABET INC CLASS A", None, "ALPHABET INC"),
        ("Alphabet Inc. Class C", None, "ALPHABET INC"),
        ("META PLATFORMS INC CLASS A", None, "META PLATFORMS INC"),
        ("BERKSHIRE HATHAWAY INC CLASS B", None, "BERKSHIRE HATHAWAY INC"),
        ("FOX CORP CL A", None, "FOX CORP"),
        ("NESTLE SA REG", None, "NESTLE SA"),
        ("AT&T INC", None, "AT&T INC"),
        ("Some Odd Name", "GOOGL", "ALPHABET INC"),
        ("  apple   inc  ", None, "APPLE INC"),
    ],
)
def test_issuer_key(name, ticker, key):
    assert issuer_key(name, ticker) == key


def test_parse_prices_sorts_by_date():
    text = "Date,Open,High,Low,Close,Volume\n2026-10-15,1,1,1,101.5,10\n2026-10-14,1,1,1,100.0,10\n"
    prices = parse_prices(text)
    assert list(prices) == [100.0, 101.5]
    assert prices.index[0] == pd.Timestamp("2026-10-14")
    assert prices.name == "close"


def test_parse_prices_needs_a_close_column():
    with pytest.raises(ValueError):
        parse_prices("Date,Price\n2026-10-15,100\n")


def test_simple_returns():
    prices = pd.Series([100.0, 110.0, 99.0], index=pd.bdate_range("2026-01-05", periods=3))
    assert list(simple_returns(prices)) == pytest.approx([0.10, -0.10])


def test_counterparties_file(counterparties):
    assert counterparties.deposits.to_dict() == pytest.approx({"CORRIB BANK AG": 0.185, "LIFFEY BANK PLC": 0.03})
    assert len(counterparties.otc) == 4
    assert counterparties.otc["is_credit_institution"].dtype == bool
    northwind = counterparties.otc.loc[counterparties.otc["counterparty"] == "NORTHWIND MARKETS LTD"]
    assert not northwind["is_credit_institution"].iloc[0]


def test_fund_config_is_valid():
    funds = load_funds()
    assert funds
    for ticker, fund in funds.items():
        assert ticker == fund.ticker.upper()
        assert fund.regime in REGIMES
        assert fund.product_id and fund.slug and fund.fund_file


def test_unknown_config_keys_are_ignored(tmp_path):
    path = tmp_path / "funds.json"
    entry = dict(ticker="test", name="Test", product_id="1", slug="test", regime="standard", fund_file="Test_fund", comment="x")
    path.write_text(json.dumps({"funds": [entry]}))
    assert load_funds(path)["TEST"].name == "Test"


def test_holdings_url():
    fund = Fund("CNDX", "Example", "253741", "example-slug", "index_tracker", "Example_fund", file_ticker="CSNDX")
    url = holdings_url(fund)
    assert url.startswith("https://www.ishares.com/ch/individual/en/products/253741/example-slug/")
    assert "fileType=csv" in url and "fileName=CSNDX_holdings" in url


def test_fund_file_url():
    fund = Fund("IUIT", "Example", "280510", "example-slug", "index_tracker", "Example-UCITS-ETF-USD_fund", site="ch/professionals/en")
    assert fund_file_url(fund) == (
        "https://www.ishares.com/ch/professionals/en/products/280510/example-slug/"
        "1535604580403.ajax?fileType=xls&fileName=Example-UCITS-ETF-USD_fund&dataType=fund"
    )


# ---------------------------------------------------------------------------
# The fund data file and the NAV history
# ---------------------------------------------------------------------------


def test_spreadsheet_sheets_and_cells():
    sheets = parse_spreadsheet_xml((FIXTURES / "CNDX_fund.xls").read_text(encoding="utf-8"))
    assert list(sheets) == ["Holdings", "Overview", "Historical", "Performance"]
    assert sheets["Holdings"][3] == ["Fund Holdings as of", "04/Dec/2026"]
    assert sheets["Historical"][0][:3] == ["As Of", "Currency", "NAV per Share"]


def test_a_bare_ampersand_is_read():
    # iShares writes "S&P 500" into the file unescaped, which strict XML parsers refuse.
    sheets = parse_spreadsheet_xml((FIXTURES / "IUIT_fund.xls").read_text(encoding="utf-8"))
    assert sheets["Overview"][0] == ["iShares S&P 500 Information Technology Sector UCITS ETF"]


def test_a_cell_with_an_index_skips_columns():
    xml = (
        '<?xml version="1.0"?><ss:Workbook xmlns:ss="urn:schemas-microsoft-com:office:spreadsheet">'
        '<ss:Worksheet ss:Name="S"><ss:Table><ss:Row><ss:Cell><ss:Data ss:Type="String">a</ss:Data></ss:Cell>'
        '<ss:Cell ss:Index="3"><ss:Data ss:Type="String">c</ss:Data></ss:Cell></ss:Row></ss:Table></ss:Worksheet></ss:Workbook>'
    )
    assert parse_spreadsheet_xml(xml) == {"S": [["a", "", "c"]]}


@pytest.mark.parametrize("text", ["<html>Sorry</html>", "not xml at all", ""])
def test_a_file_that_is_not_a_spreadsheet_raises(text):
    with pytest.raises(ValueError):
        parse_spreadsheet_xml(text)


def test_the_fund_file():
    fund_file = parse_fund_file((FIXTURES / "CNDX_fund.xls").read_text(encoding="utf-8"))
    assert fund_file.overview["Benchmark Index"] == "NASDAQ 100 Index"
    assert fund_file.overview["Use of Income"] == "Accumulating"
    history = fund_file.history
    assert list(history.index.date) == [
        dt.date(2010, 1, 26), dt.date(2026, 11, 30), dt.date(2026, 12, 1), dt.date(2026, 12, 2), dt.date(2026, 12, 3), dt.date(2026, 12, 4)
    ]
    assert history.loc["2026-12-04", "nav"] == pytest.approx(1545.97818)
    assert history.loc["2026-12-04", "benchmark_index"] == pytest.approx(1683.357303)


def test_the_two_layouts_of_the_historical_sheet():
    # The CNDX file says "Net Assets of Share Class" and "Share Class Return
    # Series" where the IUIT file says "Total Net Assets" and "Fund Return Series".
    history = parse_fund_file((FIXTURES / "IUIT_fund.xls").read_text(encoding="utf-8")).history
    assert history.loc["2026-12-04", "net_assets"] == pytest.approx(17_409_084_400.05)
    assert history.loc["2026-12-04", "fund_index"] == pytest.approx(879.414348)


def test_a_fund_file_without_history_raises():
    xml = '<?xml version="1.0"?><ss:Workbook xmlns:ss="urn:schemas-microsoft-com:office:spreadsheet"><ss:Worksheet ss:Name="Holdings"/></ss:Workbook>'
    with pytest.raises(ValueError, match="Historical"):
        parse_fund_file(xml)


HISTORY = [
    ["As Of", "Currency", "NAV per Share", "Shares Outstanding", "Net Assets of Share Class", "Share Class Return Series", "Benchmark Return Series"],
    ["30/Nov/2026", "USD", "1555.355011", "18528791", "28818847938.54", "1637.241695", "1693.611922"],
    ["27/Nov/2026", "USD", "1535.922878", "18423491", "28297061319.9", "--", "--"],
    ["26/Nov/2026", "USD", "1496.902532", "18423491", "27578170332.68", "1575.711797", "1629.863392"],
    ["25/Nov/2026", "USD", "1496.914258", "18335286", "27446351030.05", "1575.72414", "1629.863392"],
]


def test_history_rows_come_back_in_date_order():
    history = parse_history_rows(HISTORY)
    assert list(history.index.date) == [dt.date(2026, 11, d) for d in (25, 26, 27, 30)]
    assert math.isnan(history.loc["2026-11-27", "benchmark_index"])


def test_fund_returns_use_every_nav():
    returns = fund_returns(parse_history_rows(HISTORY))
    # 1496.902532 / 1496.914258 - 1, then 1535.922878 / 1496.902532 - 1, then 1555.355011 / 1535.922878 - 1
    assert list(returns) == pytest.approx([-7.8334e-6, 0.026067, 0.012652], abs=1e-6)


def test_benchmark_returns_skip_the_day_after_a_gap():
    # November 26 is Thanksgiving: the index doesn't move. November 27 has no
    # level, so neither it nor November 30 gets a return.
    returns = benchmark_returns(parse_history_rows(HISTORY))
    assert list(returns.index.date) == [dt.date(2026, 11, 26)]
    assert returns.iloc[0] == 0.0


def test_a_history_without_a_benchmark_has_no_benchmark_returns():
    rows = [r[:5] for r in HISTORY]
    assert benchmark_returns(parse_history_rows(rows)) is None


def test_a_day_listed_twice_raises():
    with pytest.raises(ValueError, match="twice"):
        parse_history_rows(HISTORY + [HISTORY[1]])


def test_a_history_without_a_nav_column_raises():
    with pytest.raises(ValueError, match="NAV per Share"):
        parse_history_rows([["As Of", "Price"], ["30/Nov/2026", "1"]])


def test_history_csv_keeps_the_values_as_published(tmp_path):
    text = history_csv(HISTORY, since=dt.date(2026, 11, 26))
    assert text.splitlines()[0].startswith("As Of,Currency,NAV per Share")
    assert text.splitlines()[2] == "27/Nov/2026,USD,1535.922878,18423491,28297061319.9,--,--"
    assert len(text.splitlines()) == 4  # the header and three days from November 26 on
    path = tmp_path / "history.csv"
    path.write_text(text)
    assert len(read_history_file(path)) == 3


def test_the_saved_history(cndx_history, cndx_returns, cndx_benchmark_returns):
    assert len(cndx_history) == 996
    assert cndx_history.index[0].date() == dt.date(2023, 1, 3) and cndx_history.index[-1].date() == dt.date(2026, 12, 4)
    assert len(cndx_returns) == 995
    assert len(cndx_benchmark_returns) == 989  # three days without a level, each costing two returns


def test_finding_rejects_unknown_status():
    with pytest.raises(ValueError):
        Finding("single_issuer", "A", 0.05, 0.10, "fine")


def test_finding_headroom_and_utilization():
    f = Finding("single_issuer", "A", 0.08, 0.10, "ok")
    assert f.headroom == pytest.approx(0.02)
    assert f.utilization == pytest.approx(0.8)
