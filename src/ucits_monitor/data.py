"""Downloading and parsing public data.

* Fund holdings: the daily holdings file iShares publishes for each UCITS ETF.
* NAV history: the fund data file iShares publishes next to it, a
  spreadsheet whose Historical sheet has the NAV per share for every dealing
  day since launch and the level of the fund's benchmark index on the same
  days.
* Counterparties: deposits and OTC derivative exposures, from a CSV you supply.
  Public holdings files do not show which bank holds the cash or who the
  derivative counterparties are, so without a file those checks don't run.

Downloads are kept as received in data/cache, so a second run the same day
works offline.

Since December 2026 the old download links on the fund pages send back the
page itself. Holdings now come from the JSON feed behind the page's holdings
table, written out in the holdings file's CSV layout, and the fund data file
from the address behind the page's "Download" button. The old links are
still tried if the new ones fail.
"""

from __future__ import annotations

import csv
import dataclasses
import datetime as dt
import io
import json
import pathlib
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import pandas as pd

from .issuers import issuer_key

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "funds.json"
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"

ISHARES_HOLDINGS_URL = (
    "https://www.ishares.com/{site}/products/{product_id}/{slug}/"
    "{ajax}.ajax?fileType=csv&fileName={ticker}_holdings&dataType=fund"
)
ISHARES_FUND_FILE_URL = (
    "https://www.ishares.com/{site}/products/{product_id}/{slug}/"
    "{ajax}.ajax?fileType=xls&fileName={file}&dataType=fund"
)
# The "Download Holdings" and "Download" links on iShares' Swiss site. Other
# country sites use other ajax numbers; config/funds.json can override them.
ISHARES_DEFAULT_SITE = "ch/individual/en"
ISHARES_DEFAULT_AJAX = "1495092304805"
ISHARES_FUND_FILE_AJAX = "1535604580403"

# The feed behind the holdings table and the fund data file behind "Download".
ISHARES_FEED_URL = (
    "https://www.ishares.com/varnish-api/uk-retail01-product-data/product-data/api/v2/get-product-data"
    "?appSubType=ISHARES&appType=PRODUCT_PAGE&component=holdings.all&excludeContent=true&includeConfig=true"
    "&locale={locale}&portfolioId={product_id}&targetSite={target_site}&userType={user_type}"
)
ISHARES_DOCUMENT_URL = (
    "https://www.ishares.com/varnish-api/uk-retail01-product-data/product-data/api/v1/get-fund-document"
    "?appSubType=ISHARES&appType=PRODUCT_PAGE&component=fundDownloadV2"
    "&locale={locale}&portfolioId={product_id}&targetSite={target_site}&userType={user_type}"
)
# The feed's fields, in the order of the holdings file's columns. A fund's
# feed only has the fields that apply to it.
FEED_COLUMNS = (
    ("Ticker", "ticker"),
    ("Name", "issueName"),
    ("Type", "secGroup"),
    ("Sector", "sectorName"),
    ("Asset Class", "assetClass"),
    ("Market Value", "marketValue"),
    ("Weight (%)", "holdingPercent"),
    ("Notional Value", "notionalValue"),
    ("Shares", "unitsHeld"),
    ("Par Value", "parValue"),
    ("Price", "unitPrice"),
    ("Location", "countryOfRisk"),
    ("Exchange", "exchange"),
    ("Duration", "duration"),
    ("Maturity", "maturityDate"),
    ("Coupon (%)", "couponRate"),
    ("Market Currency", "marketCurrencyCode"),
    ("Effective Date", "issueDate"),
)
FEED_DATES = {"maturityDate", "issueDate"}
MONTH_NAMES = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
# Worth asking again: a busy server or one that is briefly down.
RETRY_STATUS = {429, 500, 502, 503, 504}

# iShares turns away requests that don't look like they come from a browser.
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)


def sample_holdings_path(ticker: str) -> pathlib.Path:
    """The holdings file saved in data/samples for a fund."""
    return SAMPLES_DIR / f"{ticker.upper()}_holdings.csv"


def sample_history_path(ticker: str) -> pathlib.Path:
    """The NAV history saved in data/samples for a fund."""
    return SAMPLES_DIR / f"{ticker.upper()}_history.csv"


# ---------------------------------------------------------------------------
# Fund configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Fund:
    ticker: str
    name: str
    product_id: str
    slug: str
    regime: str
    fund_file: str  # the file name iShares uses for the fund data spreadsheet
    reference_name: str | None = None  # the benchmark, used as the reference portfolio for relative VaR
    site: str = ISHARES_DEFAULT_SITE
    holdings_ajax: str = ISHARES_DEFAULT_AJAX
    fund_file_ajax: str = ISHARES_FUND_FILE_AJAX
    file_ticker: str | None = None  # the ticker iShares uses in the holdings file name, if different
    notes: str = ""


def load_funds(path: pathlib.Path = CONFIG_PATH) -> dict[str, Fund]:
    """Read config/funds.json. Keys the Fund class does not know are ignored."""
    raw = json.loads(pathlib.Path(path).read_text())
    known = {f.name for f in dataclasses.fields(Fund)}
    funds = {}
    for entry in raw["funds"]:
        fund = Fund(**{k: v for k, v in entry.items() if k in known})
        funds[fund.ticker.upper()] = fund
    return funds


# ---------------------------------------------------------------------------
# Holdings
# ---------------------------------------------------------------------------

_COLUMN_MAP = {
    "ticker": "ticker",
    "issuer ticker": "ticker",
    "name": "name",
    "sector": "sector",
    "asset class": "asset_class",
    "market value": "market_value",
    "weight (%)": "weight_pct",
    "notional value": "notional_value",
    "shares": "quantity",
    "nominal": "quantity",
    "price": "price",
    "location": "location",
    "location of risk": "location",
    "exchange": "exchange",
    "currency": "currency",
    "market currency": "market_currency",
}

_DATE_FORMATS = ("%d/%b/%Y", "%b %d, %Y", "%d-%b-%Y", "%Y-%m-%d", "%d/%m/%Y", "%d %b %Y", "%a, %d %b %Y")


@dataclass(frozen=True)
class Holdings:
    fund: str
    as_of: dt.date | None
    frame: pd.DataFrame


def _to_number(value: str) -> float:
    # Thousands separators vary by site: 1,234.56 or 1’234.56 (Swiss)
    text = str(value).strip()
    for sep in (",", "’", "'", "\xa0", " ", "%"):
        text = text.replace(sep, "")
    if text in {"", "-", "--", "N/A", "n/a"}:
        return float("nan")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _parse_date(text: str) -> dt.date | None:
    text = text.strip().strip('"').strip().replace("Sept", "Sep")
    for fmt in _DATE_FORMATS:
        try:
            return dt.datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def parse_holdings(text: str) -> tuple[dt.date | None, pd.DataFrame]:
    """Parse an iShares holdings CSV into (as_of_date, frame).

    The frame has one row per holding with canonical columns, including
    weight as a fraction of NAV and an issuer key for aggregation.
    """
    text = text.lstrip("﻿")
    lines = text.splitlines()

    as_of = None
    header_idx = None
    for i, line in enumerate(lines):
        low = line.lower()
        if as_of is None and "holdings as of" in low:
            parts = next(csv.reader([line]))
            if len(parts) > 1:
                as_of = _parse_date(parts[1])
        if low.startswith("ticker") or ("weight (%)" in low and "name" in low):
            header_idx = i
            break
    if header_idx is None:
        raise ValueError("Could not find the holdings table header (a row starting 'Ticker').")

    rows = []
    reader = csv.reader(io.StringIO("\n".join(lines[header_idx:])))
    header = [h.strip() for h in next(reader)]
    for row in reader:
        if not row or all(not cell.strip() for cell in row):
            break  # the table ends at the first blank line
        if len(row) < len(header) - 1:
            break  # disclaimer text after the table
        rows.append(row[: len(header)] + [""] * (len(header) - len(row)))

    frame = pd.DataFrame(rows, columns=header)
    frame.columns = [_COLUMN_MAP.get(c.strip().lower(), c.strip().lower().replace(" ", "_")) for c in frame.columns]

    for col in ("market_value", "weight_pct", "notional_value", "quantity", "price"):
        if col in frame.columns:
            frame[col] = frame[col].map(_to_number)
    if "weight_pct" not in frame.columns:
        raise ValueError("Holdings file has no 'Weight (%)' column.")

    frame["weight"] = frame["weight_pct"] / 100.0
    frame["asset_class"] = frame.get("asset_class", pd.Series("Equity", index=frame.index)).astype(str).str.strip()
    frame["issuer"] = [issuer_key(n, t) for n, t in zip(frame["name"], frame.get("ticker", [None] * len(frame)))]
    frame = frame.dropna(subset=["weight"]).reset_index(drop=True)
    return as_of, frame


def _http_get(url: str, attempts: int = 3, pause: float = 10.0) -> bytes:
    """The body at url. A dropped connection, a timeout or a busy server gets
    up to `attempts` tries, `pause` seconds apart; any other answer is final,
    and an error status raises."""
    import requests  # imported here so the parsers work without network libraries

    for attempt in range(1, attempts + 1):
        try:
            response = requests.get(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"}, timeout=60)
        except (requests.ConnectionError, requests.Timeout):
            if attempt == attempts:
                raise
        else:
            if response.status_code not in RETRY_STATUS or attempt == attempts:
                response.raise_for_status()
                return response.content
        time.sleep(pause)


def site_params(fund: Fund) -> dict[str, str]:
    """The feed's names for a fund's site: ch/individual/en is targetSite
    ishares-ch, locale en_CH and userType individual."""
    parts = fund.site.strip("/").split("/")
    if len(parts) != 3:
        raise ValueError(f"site should look like ch/individual/en, got {fund.site!r}")
    country, audience, language = parts
    return {
        "target_site": f"ishares-{country}",
        "locale": f"{language}_{country.upper()}",
        "user_type": "individual" if audience == "individual" else "institutional",
    }


def feed_url(fund: Fund) -> str:
    return ISHARES_FEED_URL.format(product_id=fund.product_id, **site_params(fund))


def document_url(fund: Fund) -> str:
    return ISHARES_DOCUMENT_URL.format(product_id=fund.product_id, **site_params(fund))


def feed_date(value) -> str:
    """20261217 in the feed is '17/Dec/2026' in the holdings file."""
    text = str(value)
    if not (text.isdigit() and len(text) == 8 and 1 <= int(text[4:6]) <= 12):
        raise ValueError(f"not a date in the feed's format: {value!r}")
    return f"{text[6:]}/{MONTH_NAMES[int(text[4:6]) - 1]}/{text[:4]}"


def _feed_cell(field_name: str, value) -> str:
    if value is None or value == "":
        return "-"
    if field_name in FEED_DATES:
        return feed_date(value)
    if isinstance(value, float):
        return repr(value)
    return str(value)


def holdings_csv(feed: dict) -> str:
    """The holdings feed written out in the holdings file's CSV layout, so it
    reads like a downloaded file. Numbers keep the feed's full precision and
    have no thousands separators."""
    try:
        points = feed["componentsByNameMap"]["holdings"]["containersByNameMap"]["all"]["dataPointsByNameMap"]
        as_of = feed_date(points["asOfDate"]["value"])
    except (KeyError, TypeError):
        raise ValueError("the holdings feed has no holdings table") from None
    columns = [(header, name) for header, name in FEED_COLUMNS if name in points]
    values = [points[name].get("value") or [] for _, name in columns]
    count = len(values[0]) if values else 0
    if not count or any(len(v) != count for v in values):
        raise ValueError("the holdings feed has no holdings, or columns of different lengths")
    out = io.StringIO()
    out.write(f'Fund Holdings as of,"{as_of}"\n \n')
    out.write(",".join(header for header, _ in columns) + "\n")
    writer = csv.writer(out, quoting=csv.QUOTE_ALL, lineterminator="\n")
    for i in range(count):
        writer.writerow([_feed_cell(name, v[i]) for (_, name), v in zip(columns, values)])
    return out.getvalue()


def _from_feed(fund: Fund) -> bytes:
    body = _http_get(feed_url(fund))
    try:
        feed = json.loads(body.decode("utf-8-sig"))
    except ValueError:
        raise ValueError(f"sent something other than JSON: {body[:60]!r}") from None
    return holdings_csv(feed).encode("utf-8")


def download_holdings(fund: Fund) -> bytes:
    """Today's holdings file for a fund, in iShares' CSV layout: from the
    holdings feed, or from the old CSV link if the feed fails. An answer is
    only used if it reads as a holdings file."""
    problems = []
    for source, get in (("the holdings feed", lambda: _from_feed(fund)), ("the CSV link", lambda: _http_get(holdings_url(fund)))):
        try:
            raw = get()
            parse_holdings(raw.decode("utf-8-sig"))
            return raw
        except Exception as exc:  # the network, the JSON or the file itself
            problems.append(f"{source}: {exc}")
    raise ValueError(f"iShares sent no usable holdings for {fund.ticker}. " + "; ".join(problems))


def download_fund_file(fund: Fund) -> bytes:
    """Today's fund data file for a fund: from the page's "Download" address,
    or from the old link if that fails. An answer is only used if it reads as
    a fund data file."""
    problems = []
    for source, url in (("the download address", document_url(fund)), ("the old link", fund_file_url(fund))):
        try:
            raw = _http_get(url)
            parse_fund_file(raw.decode("utf-8-sig"))
            return raw
        except Exception as exc:
            problems.append(f"{source}: {exc}")
    raise ValueError(f"iShares sent no usable fund data file for {fund.ticker}. " + "; ".join(problems))


def holdings_url(fund: Fund) -> str:
    return ISHARES_HOLDINGS_URL.format(
        site=fund.site,
        product_id=fund.product_id,
        slug=fund.slug,
        ajax=fund.holdings_ajax,
        ticker=fund.file_ticker or fund.ticker,
    )


def _today_cache(name: str) -> pathlib.Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{name}_{dt.date.today():%Y-%m-%d}"


def load_holdings(fund: Fund, use_cache: bool = True) -> Holdings:
    """Download the latest holdings file (or read today's cached copy) and parse it."""
    cache = _today_cache(f"{fund.ticker}_holdings").with_suffix(".csv")
    if use_cache and cache.exists():
        file_date, frame = parse_holdings(cache.read_bytes().decode("utf-8-sig"))
    else:
        raw = download_holdings(fund)  # checked before it is cached
        file_date, frame = parse_holdings(raw.decode("utf-8-sig"))
        cache.write_bytes(raw)
    return Holdings(fund=fund.ticker, as_of=file_date, frame=frame)


def read_holdings_file(path: pathlib.Path | str, fund: str = "FILE") -> Holdings:
    """Parse a holdings CSV already on disk."""
    as_of, frame = parse_holdings(pathlib.Path(path).read_text(encoding="utf-8-sig"))
    return Holdings(fund=fund, as_of=as_of, frame=frame)


# ---------------------------------------------------------------------------
# The fund data file and its NAV history
# ---------------------------------------------------------------------------

SS = "{urn:schemas-microsoft-com:office:spreadsheet}"
# A bare & is not allowed in XML, but iShares writes fund names like "S&P 500"
# into the file as they are. Anything that is not already an entity gets escaped.
_BARE_AMPERSAND = re.compile(r"&(?!amp;|lt;|gt;|quot;|apos;|#\d+;|#x[0-9a-fA-F]+;)")

# The Historical sheet's columns, by the names the files use.
_HISTORY_COLUMNS = {
    "as of": "date",
    "nav per share": "nav",
    "shares outstanding": "shares",
    "net assets of share class": "net_assets",
    "total net assets": "net_assets",
    "share class return series": "fund_index",
    "fund return series": "fund_index",
    "benchmark return series": "benchmark_index",
}


def fund_file_url(fund: Fund) -> str:
    return ISHARES_FUND_FILE_URL.format(
        site=fund.site, product_id=fund.product_id, slug=fund.slug, ajax=fund.fund_file_ajax, file=fund.fund_file
    )


def parse_spreadsheet_xml(text: str) -> dict[str, list[list[str]]]:
    """The sheets of an XML Spreadsheet 2003 file (what iShares sends as .xls),
    as {sheet name: rows of cell text}.

    A cell with ss:Index sits at that column (counting from 1), so the cells
    it skips come back as empty strings.

    Raises ValueError when the text is not such a file.
    """
    text = _BARE_AMPERSAND.sub("&amp;", text.lstrip("﻿"))
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError(f"not a spreadsheet file: {exc}") from None
    if root.tag != f"{SS}Workbook":
        raise ValueError("not a spreadsheet file: the root is not a Workbook")
    sheets = {}
    for sheet in root.iter(f"{SS}Worksheet"):
        rows = []
        for row in sheet.iter(f"{SS}Row"):
            cells: list[str] = []
            for cell in row.iter(f"{SS}Cell"):
                index = cell.get(f"{SS}Index")
                if index:
                    cells.extend([""] * (int(index) - 1 - len(cells)))
                cells.append("".join(cell.itertext()).strip())
            rows.append(cells)
        sheets[sheet.get(f"{SS}Name")] = rows
    return sheets


def parse_history_rows(rows: list[list[str]]) -> pd.DataFrame:
    """The Historical sheet, as rows of text with the header first, turned into
    one row per dealing day in date order.

    Columns: nav (NAV per share), shares, net_assets, fund_index (the share
    class total return index) and benchmark_index (the benchmark's index on
    the same days). A value the file gives as "--" is NaN: iShares publishes
    the NAV on days when the index is not calculated, and on those days the
    two return series are blank.

    Raises ValueError when there is no date or NAV column, a date can't be
    read, or a day appears twice.
    """
    if not rows:
        raise ValueError("the history has no rows")
    header = [_HISTORY_COLUMNS.get(h.strip().lower(), h.strip().lower()) for h in rows[0]]
    if "date" not in header or "nav" not in header:
        raise ValueError(f"the history needs As Of and NAV per Share columns, got {rows[0]}")
    records = [dict(zip(header, r)) for r in rows[1:] if any(cell.strip() for cell in r)]
    dates = []
    for r in records:
        day = _parse_date(r["date"])
        if day is None:
            raise ValueError(f"can't read the date {r['date']!r}")
        dates.append(day)
    frame = pd.DataFrame(
        {col: [_to_number(r.get(col, "")) for r in records] for col in ("nav", "shares", "net_assets", "fund_index", "benchmark_index")},
        index=pd.DatetimeIndex(pd.to_datetime(dates), name="date"),
    )
    if frame.index.duplicated().any():
        raise ValueError(f"the history lists {frame.index[frame.index.duplicated()][0].date()} twice")
    return frame.sort_index()


@dataclass
class FundFile:
    """What the fund data file says: the facts on its Overview sheet and the NAV history."""

    overview: dict[str, str]
    history: pd.DataFrame
    history_rows: list[list[str]] = field(repr=False, default_factory=list)  # the Historical sheet as published


def history_sheet(sheets: dict[str, list[list[str]]]) -> list[list[str]]:
    """The NAV history in the Historical sheet's layout, header first.

    Files from before December 2026 have that sheet. Newer ones split it in
    two: Historical NAVs, with the date and the NAV per share, and Growth of
    Hypothetical 10,000, with the share class and its benchmark as total
    return series. The two are joined on the date. A NAV day with no
    benchmark level gets "--", as the old sheet had on days the index wasn't
    calculated.

    Raises ValueError when the file has neither layout.
    """
    if "Historical" in sheets:
        return sheets["Historical"]
    navs = sheets.get("Historical NAVs")
    if navs is None:
        raise ValueError(f"the fund file has no Historical or Historical NAVs sheet, only {', '.join(sheets) or 'nothing'}")
    growth = next((rows for name, rows in sheets.items() if name.startswith("Growth of Hypothetical")), [])
    levels = {}
    for r in growth[1:]:
        day = _parse_date(r[0]) if r else None
        if day is not None and len(r) >= 3:
            levels[day] = (r[1] or "--", r[2] or "--")
    rows = [["As Of", "NAV per Share", "Share Class Return Series", "Benchmark Return Series"]]
    for r in navs[1:]:
        day = _parse_date(r[0]) if r else None
        if day is None or len(r) < 2 or not r[1].strip():
            continue  # blank rows and the notes under the table
        rows.append([r[0], r[1], *levels.get(day, ("--", "--"))])
    if len(rows) == 1:
        raise ValueError("the Historical NAVs sheet has no NAVs")
    return rows


def parse_fund_file(text: str) -> FundFile:
    """Read the fund data spreadsheet iShares publishes for a fund, in either
    layout (see history_sheet). The facts come from its Overview sheet, or
    Key Facts in newer files.

    Raises ValueError when it has no NAV history.
    """
    sheets = parse_spreadsheet_xml(text)
    rows = history_sheet(sheets)
    facts = sheets.get("Overview") or sheets.get("Key Facts") or []
    overview = {r[0]: r[1] for r in facts if len(r) >= 2 and r[0]}
    return FundFile(overview=overview, history=parse_history_rows(rows), history_rows=rows)


def history_csv(rows: list[list[str]], since: dt.date | None = None) -> str:
    """The Historical sheet as CSV text, header first, values exactly as
    published. since keeps only the days from that date on."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(rows[0])
    for r in rows[1:]:
        if not any(cell.strip() for cell in r):
            continue
        if since is not None and (_parse_date(r[0]) or dt.date.min) < since:
            continue
        writer.writerow(r)
    return out.getvalue()


def read_history_file(path: pathlib.Path | str) -> pd.DataFrame:
    """A NAV history saved as CSV in the Historical sheet's layout (see history_csv)."""
    rows = list(csv.reader(io.StringIO(pathlib.Path(path).read_text(encoding="utf-8-sig"))))
    return parse_history_rows(rows)


def load_fund_file(fund: Fund, use_cache: bool = True) -> FundFile:
    """Download the fund data file (or read today's cached copy) and parse it."""
    cache = _today_cache(f"{fund.ticker}_fund").with_suffix(".xls")
    if use_cache and cache.exists():
        return parse_fund_file(cache.read_bytes().decode("utf-8-sig"))
    raw = download_fund_file(fund)  # checked before it is cached
    parsed = parse_fund_file(raw.decode("utf-8-sig"))
    cache.write_bytes(raw)
    return parsed


def fund_returns(history: pd.DataFrame) -> pd.Series:
    """Daily returns of the NAV per share, r_t = NAV_t / NAV_(t-1) - 1, one
    for each dealing day after the first. For an accumulating share class
    the NAV per share is a total return series, since income stays in the fund.
    """
    nav = history["nav"].dropna()
    return (nav / nav.shift(1) - 1.0).dropna().rename("return")


def benchmark_returns(history: pd.DataFrame) -> pd.Series | None:
    """Daily returns of the benchmark index on the fund's dealing days,
    b_t = B_t / B_(t-1) - 1. A day without an index level, and the day after
    it, get no return, so every return covers one dealing day, the same as
    the fund's. None when the history has no benchmark levels.
    """
    levels = history["benchmark_index"]
    if levels.notna().sum() < 2:
        return None
    return (levels / levels.shift(1) - 1.0).dropna().rename("return")


# ---------------------------------------------------------------------------
# Prices from a file of your own
# ---------------------------------------------------------------------------


def parse_prices(text: str) -> pd.Series:
    """Parse a Date/Close CSV into a Series of closes by date."""
    frame = pd.read_csv(io.StringIO(text))
    frame.columns = [c.strip().lower() for c in frame.columns]
    if "date" not in frame.columns or "close" not in frame.columns:
        first_line = text.strip().splitlines()[0][:80] if text.strip() else "an empty file"
        raise ValueError(f"Expected a CSV with Date and Close columns, got: {first_line}")
    series = pd.Series(
        pd.to_numeric(frame["close"], errors="coerce").to_numpy(),
        index=pd.to_datetime(frame["date"]),
        name="close",
    )
    return series.dropna().sort_index()


def read_prices_file(path: pathlib.Path | str) -> pd.Series:
    return parse_prices(pathlib.Path(path).read_text())


def simple_returns(prices: pd.Series) -> pd.Series:
    """Daily simple returns, r_t = P_t / P_(t-1) - 1."""
    return prices.pct_change().dropna().rename("return")


# ---------------------------------------------------------------------------
# Counterparties (deposits and OTC derivatives)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Counterparties:
    deposits: pd.Series  # index: body, values: fraction of NAV
    otc: pd.DataFrame  # columns: counterparty, exposure, is_credit_institution


def read_counterparties(path: pathlib.Path | str) -> Counterparties:
    """Read deposits and OTC exposures from a CSV with columns
    type (deposit|otc), body, exposure_pct, is_credit_institution (yes|no).
    Lines starting with # are comments."""
    frame = pd.read_csv(path, comment="#")
    frame.columns = [c.strip().lower() for c in frame.columns]
    frame["body"] = [issuer_key(b) for b in frame["body"]]
    frame["exposure"] = frame["exposure_pct"].astype(float) / 100.0
    kind = frame["type"].str.strip().str.lower()

    dep = frame.loc[kind == "deposit"].groupby("body")["exposure"].sum().rename("exposure")
    otc = frame.loc[kind == "otc", ["body", "exposure", "is_credit_institution"]].rename(columns={"body": "counterparty"})
    otc["is_credit_institution"] = otc["is_credit_institution"].astype(str).str.strip().str.lower().isin({"yes", "true", "1", "y"})
    return Counterparties(deposits=dep, otc=otc.reset_index(drop=True))

