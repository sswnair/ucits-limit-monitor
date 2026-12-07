"""Write the figures in docs/ as standalone SVG files.

    python scripts/make_figures.py                     both funds, from the files in data/samples
    python scripts/make_figures.py --live --out DIR    both funds, from today's files from iShares

For each fund it draws the largest issuers against the fund's limits
(docs/<TICKER>-issuers.svg) and the VaR backtest (docs/<TICKER>-backtest.svg).
The figures use plain colors and no scripts, so they show the same anywhere
an image does, the README on GitHub included.
"""

from __future__ import annotations

import argparse
import html
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ucits_monitor.data import (  # noqa: E402
    benchmark_returns,
    fund_returns,
    load_fund_file,
    load_funds,
    load_holdings,
    read_history_file,
    read_holdings_file,
    sample_history_path,
    sample_holdings_path,
)
from ucits_monitor.engine import resolve_regime, run_limit_checks, run_var_checks  # noqa: E402
from ucits_monitor.report import _nice_step, _ticks, fmt_date  # noqa: E402

WIDTH = 808
TEAL, MUTED_BAR, RED, INK, GREY, GRID, BAR = "#13867a", "#b9cbe3", "#a1352a", "#0b0b0b", "#52514e", "#ecebe7", "#cfcac0"
STYLE = f"""<style>
text {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; }}
.title {{ font-size: 15px; font-weight: 600; fill: {INK}; }}
.legend-text {{ font-size: 13px; fill: {GREY}; }}
.chart text {{ font-size: 12px; }}
.chart .axis {{ fill: {GREY}; }}
.chart .value {{ fill: {INK}; }}
.chart .grid {{ stroke: {GRID}; stroke-width: 1; }}
.chart .base {{ stroke: #c9c5b9; stroke-width: 1; }}
</style>"""


def pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%".replace("-", "\u2212")


def page(title: str, legend: list[tuple[str, str, str]], chart: str, chart_height: int) -> str:
    """The frame every figure shares: a title, a legend row and the chart below them."""
    height = 76 + chart_height + 20
    title = html.escape(title, quote=True)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" viewBox="0 0 {WIDTH} {height}" role="img" aria-label="{title}">',
        STYLE,
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="24" y="38" class="title">{title}</text>',
    ]
    x = 24.0
    for kind, color, label in legend:
        if kind == "line":
            parts.append(f'<line x1="{x:.1f}" x2="{x + 18:.1f}" y1="63" y2="63" stroke="{color}" stroke-width="2.5"/>')
            x += 24
        elif kind == "dash":
            parts.append(f'<line x1="{x:.1f}" x2="{x + 18:.1f}" y1="63" y2="63" stroke="{color}" stroke-width="2" stroke-dasharray="4 3"/>')
            x += 24
        elif kind == "dot":
            parts.append(f'<circle cx="{x + 6:.1f}" cy="63" r="5" fill="{color}"/>')
            x += 18
        else:
            parts.append(f'<rect x="{x:.1f}" y="57" width="12" height="12" rx="3" fill="{color}"/>')
            x += 18
        parts.append(f'<text x="{x:.1f}" y="67" class="legend-text">{label}</text>')
        x += 7.0 * len(label) + 22
    parts.append(f'<svg x="24" y="76" width="760" height="{chart_height}" viewBox="0 0 760 {chart_height}" class="chart" overflow="visible">')
    parts.append(chart)
    parts.append("</svg></svg>")
    return "\n".join(parts) + "\n"


def short(name: str, limit: int = 24) -> str:
    return name if len(name) <= limit else name[: limit - 1].rstrip() + "…"


def issuer_figure(result, fund_name: str, top: int = 10) -> str:
    """The largest issuers against the single-issuer limit, and the 35% limit
    for one issuer where the fund uses it."""
    exposures = result.exposures.head(top)
    singles = {f.subject: f for f in result.by_rule("single_issuer")}
    regime = result.regime
    limits = sorted({regime.single_issuer_limit} | {f.limit for f in singles.values()})
    left, right, row, top_pad = 190, 70, 26, 26
    h = top_pad + row * len(exposures) + 30
    pw = 760 - left - right
    xmax = max(max(limits), float(exposures.max())) * 1.06

    def x(v):
        return left + v / xmax * pw

    parts = []
    for t in _ticks(0, xmax, 6):
        parts.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top_pad - 6}" y2="{top_pad + row * len(exposures)}" class="grid"/>')
        parts.append(f'<text x="{x(t):.1f}" y="{top_pad + row * len(exposures) + 18}" class="axis" text-anchor="middle">{t * 100:g}%</text>')
    for i, (issuer, weight) in enumerate(exposures.items()):
        yc = top_pad + row * i + row / 2
        finding = singles.get(issuer)
        color = TEAL if finding is None or finding.limit == regime.single_issuer_limit else "#2a78d6"
        parts.append(f'<text x="{left - 10}" y="{yc + 4:.1f}" class="value" text-anchor="end">{html.escape(short(issuer))}</text>')
        parts.append(f'<rect x="{left}" y="{yc - 7:.1f}" width="{max(x(weight) - left, 0.5):.1f}" height="14" rx="2" fill="{color}"/>')
        parts.append(f'<text x="{x(weight) + 6:.1f}" y="{yc + 4:.1f}" class="value">{pct(weight, 2)}</text>')
    for limit in limits:
        label = f"{limit * 100:g}% limit" if limit == regime.single_issuer_limit else f"{limit * 100:g}% for one issuer"
        parts.append(f'<line x1="{x(limit):.1f}" x2="{x(limit):.1f}" y1="{top_pad - 10}" y2="{top_pad + row * len(exposures)}" stroke="{RED}" stroke-width="1.5" stroke-dasharray="4 3"/>')
        anchor = "end" if limit == max(limits) and len(limits) > 1 else "middle"
        parts.append(f'<text x="{x(limit):.1f}" y="{top_pad - 14}" class="axis" text-anchor="{anchor}">{label}</text>')
    parts.append(f'<line x1="{left}" x2="{left}" y1="{top_pad - 6}" y2="{top_pad + row * len(exposures)}" class="base"/>')
    title = f"{fund_name}: largest issuers on {fmt_date(result.as_of)}"
    legend = [("box", TEAL, "Within the per-issuer limit")]
    if len(limits) > 1:
        legend.append(("box", "#2a78d6", "Uses the one-issuer exception"))
    legend.append(("dash", RED, "Limit"))
    return page(title, legend, "\n".join(parts), h)


def backtest_figure(result, fund_name: str) -> str:
    """Each day's return against that morning's one-day VaR, exceptions marked."""
    bt = result.backtest
    returns = bt.returns.to_numpy(dtype=float)
    forecasts = bt.forecasts.to_numpy(dtype=float)
    hits = bt.hits.to_numpy(dtype=int)
    dates = [d.date() for d in bt.returns.index]
    n = len(returns)
    left, right, top, bottom, h = 52, 12, 10, 30, 270
    pw, ph = 760 - left - right, h - top - bottom
    lo = min(float(returns.min()), float(-forecasts.max()))
    hi = max(float(returns.max()), 0.0)
    step_y = _nice_step(hi - lo, 5)
    lo, hi = math.floor(lo / step_y) * step_y, math.ceil(hi / step_y) * step_y
    step = pw / n

    def X(i):
        return left + (i + 0.5) * step

    def Y(v):
        return top + (hi - v) / (hi - lo) * ph

    parts = []
    for t in _ticks(lo, hi, 5):
        parts.append(f'<line x1="{left}" x2="{left + pw}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" class="grid"/>')
        label = "0%" if abs(t) < 1e-12 else f"{t * 100:+g}%".replace("-", "\u2212")
        parts.append(f'<text x="{left - 8}" y="{Y(t) + 4:.1f}" class="axis" text-anchor="end">{label}</text>')
    month = None
    for i, day in enumerate(dates):
        if day.month != month:
            if month is not None and X(i) < left + pw - 20:
                label = f"{day:%b}" if day.month != 1 else f"{day:%b} {day.year}"
                parts.append(f'<text x="{X(i):.1f}" y="{top + ph + 18}" class="axis" text-anchor="middle">{label}</text>')
            month = day.month
    bar_w = max(step - 0.8, 0.8)
    zero = Y(0.0)
    for i, r in enumerate(returns):
        y, height = (Y(r), zero - Y(r)) if r >= 0 else (zero, Y(r) - zero)
        color = RED if hits[i] else BAR
        parts.append(f'<rect x="{X(i) - bar_w / 2:.2f}" y="{y:.2f}" width="{bar_w:.2f}" height="{max(height, 0.5):.2f}" fill="{color}"/>')
    parts.append(f'<line x1="{left}" x2="{left + pw}" y1="{zero:.1f}" y2="{zero:.1f}" class="base"/>')
    path = "M" + "L".join(f"{X(i):.1f},{Y(-v):.1f}" for i, v in enumerate(forecasts))
    parts.append(f'<path d="{path}" fill="none" stroke="{TEAL}" stroke-width="2"/>')
    for i in range(n):
        if hits[i]:
            parts.append(f'<circle cx="{X(i):.1f}" cy="{Y(returns[i]):.1f}" r="4" fill="{RED}" stroke="#ffffff" stroke-width="1.2"/>')
    title = (
        f"{fund_name}: {bt.exceptions} VaR exceptions in the {n} days to {fmt_date(dates[-1])}, "
        f"{bt.zone} zone"
    )
    legend = [("box", BAR, "Daily return"), ("line", TEAL, f"One-day VaR, {result.confidence:.0%}"), ("dot", RED, "Exception")]
    return page(title, legend, "\n".join(parts), h)


def short_name(name: str) -> str:
    """'iShares NASDAQ 100 UCITS ETF' is 'iShares NASDAQ 100', for titles."""
    return name.replace(" UCITS ETF", "").replace(" Sector", "")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live", action="store_true", help="today's files from iShares instead of data/samples")
    parser.add_argument("--fund", action="append", help="a ticker from config/funds.json (default: all of them)")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "docs")
    args = parser.parse_args(argv)
    funds = load_funds()
    tickers = [t.upper() for t in args.fund] if args.fund else list(funds)
    args.out.mkdir(parents=True, exist_ok=True)
    for ticker in tickers:
        fund = funds[ticker]
        if args.live:
            holdings = load_holdings(fund)
            history = load_fund_file(fund).history
        else:
            holdings = read_holdings_file(sample_holdings_path(ticker), fund=ticker)
            history = read_history_file(sample_history_path(ticker))
        limits = run_limit_checks(holdings, resolve_regime(fund.regime))
        var = run_var_checks(ticker, fund_returns(history), benchmark_returns(history), reference_name=fund.reference_name)
        for name, svg in (("issuers", issuer_figure(limits, short_name(fund.name))), ("backtest", backtest_figure(var, short_name(fund.name)))):
            path = args.out / f"{ticker}-{name}.svg"
            path.write_text(svg, encoding="utf-8")
            print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
