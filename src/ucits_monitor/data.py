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
"""

from __future__ import annotations

import csv
import dataclasses
import datetime as dt
import io
import json
import pathlib
import re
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

_DATE_FORMATS = ("%d/%b/%Y", "%b %d, %Y", "%d-%b-%Y", "%Y-%m-%d", "%d/%m/%Y", "%d %b %Y")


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


def _http_get(url: str) -> bytes:
    import requests  # imported here so the parsers work without network libraries

    response = requests.get(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"}, timeout=60)
    response.raise_for_status()
    return response.content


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
        raw = _http_get(holdings_url(fund))
        file_date, frame = parse_holdings(raw.decode("utf-8-sig"))  # fails before a bad download is cached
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


def parse_fund_file(text: str) -> FundFile:
    """Read the fund data spreadsheet iShares publishes for a fund.

    Raises ValueError when it has no Historical sheet.
    """
    sheets = parse_spreadsheet_xml(text)
    if "Historical" not in sheets:
        raise ValueError(f"the fund file has no Historical sheet, only {', '.join(sheets) or 'nothing'}")
    overview = {r[0]: r[1] for r in sheets.get("Overview", []) if len(r) >= 2 and r[0]}
    rows = sheets["Historical"]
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
    raw = _http_get(fund_file_url(fund))
    parsed = parse_fund_file(raw.decode("utf-8-sig"))  # fails before a bad download is cached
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

