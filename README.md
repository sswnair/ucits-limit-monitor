# UCITS limit monitor

[![tests](https://github.com/sswnair/ucits-limit-monitor/actions/workflows/tests.yml/badge.svg)](https://github.com/sswnair/ucits-limit-monitor/actions/workflows/tests.yml)

Checks real UCITS funds against their investment limits, from the files the fund manager publishes every day. It pulls an iShares ETF's holdings and NAV history, tests the holdings against the UCITS diversification rules, measures global exposure with Value at Risk on the fund's own NAV, and backtests the VaR model. The output is a one-page HTML report, a findings CSV, a running log of breaches and a JSON summary.

Fund administrators and depositaries run checks like these every morning. This is a compact version of that process, written in Python.

![The largest issuers of the iShares S&P 500 Information Technology Sector UCITS ETF against its limits](docs/IUIT-issuers.svg)

## What it checks

| Check | Limit | Source |
|---|---|---|
| Single issuer | 10% of NAV per issuer. Index trackers: 20%, and one issuer up to 35% in exceptional market conditions | UCITS Directive 2009/65/EC, Articles 52 and 53 |
| 5/10/40 rule | Issuers above 5% may not add up to more than 40% | Article 52 |
| Deposits | 20% with any one bank | Article 52 |
| OTC counterparty | 10% for credit institutions, 5% for anyone else | Article 52 |
| Combined exposure | Securities, deposits and OTC exposure to one body: 20% together | Article 52 |
| Global exposure, absolute VaR | 20-day 99% VaR at most 20% of NAV | CESR/10-788 |
| Global exposure, relative VaR | At most twice the VaR of an unleveraged reference portfolio | CESR/10-788 |
| Backtesting | More than 4 overshootings in 250 days at 99% must be reported | CESR/10-788 |

Limits apply to the issuer rather than the line item, so share classes count together: Alphabet's class A and class C shares are one issuer. Each result is marked OK, Warning (90% of a limit or more) or Breach.

## How to run it

```bash
git clone https://github.com/sswnair/ucits-limit-monitor.git
cd ucits-limit-monitor
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

ucits-monitor report --fund CNDX       # today's files from iShares
ucits-monitor report --sample          # the files saved in data/samples, works offline
```

Each run writes a self-contained HTML report, a findings CSV, a JSON summary and a breach log to `output/`. Other commands:

```bash
ucits-monitor report --fund IUIT                  # the second configured fund
ucits-monitor compare --fund IUIT                 # the same holdings under every rule set
ucits-monitor var --fund CNDX --method parametric
ucits-monitor limits --fund CNDX --counterparties my-deposits-and-otc.csv
ucits-monitor funds                               # what is configured
```

Add funds in `config/funds.json`. Each one needs the product number, the page name and the fund file name from the fund's page on ishares.com. With `--fail-on-breach`, the `report`, `limits` and `var` commands exit with code 2 when anything breaches, which is handy in a scheduled job. `python scripts/make_figures.py` redraws the figures in `docs/`.

## What the saved data shows

`data/samples` holds two funds' holdings for December 4, 2026 and their daily NAVs from January 3, 2023 to the same day, as iShares published them.

**iShares NASDAQ 100 UCITS ETF (CNDX).** It passes every diversification limit, even the standard UCITS ones it doesn't need to meet as an index tracker. Apple is the largest issuer at 8.66%, and the four issuers above 5% add up to 25.67%, well inside 40%. Alphabet's two share classes count as one issuer at 5.54%.

**iShares S&P 500 Information Technology Sector UCITS ETF (IUIT).** Apple is 22.92% of the fund, NVIDIA 15.48% and Microsoft 15.47%. As a standard UCITS it would breach four limits, with 60.86% in issuers above 5%. As a plain index tracker it still breaches the 20% limit with Apple. It passes only because its index caps one company at 35% and everyone else at 20%, which is what Article 53(2) allows in exceptional market conditions. The chart at the top shows it.

Global exposure, 99% VaR over 20 days from the last 250 daily NAV returns:

| | CNDX | IUIT |
|---|---|---|
| One-day VaR, historical | 4.76% | 5.87% |
| 20-day VaR, historical | 21.28% | 26.25% |
| 20-day VaR, normal distribution | 15.43% | 18.89% |
| 20-day VaR of the benchmark | 21.29% | 26.25% |
| Relative VaR, fund to benchmark (limit 2x) | 1.00x | 1.00x |
| Backtest exceptions in 250 days (about 2.5 expected) | 7, yellow zone | 6, yellow zone |

An index tracker's VaR is its index's VaR, so the relative approach passes at 1.00x. Measured against the absolute limit instead, both funds would breach: their 20-day VaR is above 20% of NAV, so neither could use the absolute approach.

![VaR backtest for the iShares NASDAQ 100 UCITS ETF](docs/CNDX-backtest.svg)

The backtest compares each morning's one-day VaR, built only from the 250 days before it, with that day's NAV return. CNDX lost more than its VaR on 7 days, against about 2.5 expected, so the model must be reported and reviewed. The Kupiec test rejects it (p = 0.019). The chart shows why. The one-day VaR fell from 4.2% to 2.4% in April 2026, when the sell-off of April 2025 dropped out of its window, and fell back to 2.4% in October, when the 3.5% loss of October 10, 2025 dropped out. The losses that came next beat it: five of the seven exceptions fall in October and November 2026, including drops of 6.35% on November 5 and 5.60% on November 20. The Christoffersen test doesn't call that clustering (p = 0.53), because the days are not back to back. The normal model gives a lower VaR, 15.43% over 20 days for CNDX, because the losses have fatter tails than a normal distribution.

## How it works

```
data.py        download and parse holdings (iShares' holdings feed, written out as their CSV) and the fund data file (iShares XML spreadsheet), with a local cache
issuers.py     clean security names into issuer keys; total weight per issuer
limits.py      the diversification checks
var.py         historical and parametric VaR, square-root-of-time scaling, rolling forecasts
backtest.py    Kupiec, Christoffersen and conditional coverage tests, Basel zones
exposure.py    absolute and relative VaR limits
engine.py      runs the checks in order and collects the findings
report.py      findings CSV, breach log, JSON summary and the HTML report
cli.py         the ucits-monitor command
```

VaR is historical simulation over the last 250 daily returns of the NAV per share at 99%, scaled to 20 days by the square root of time. Both funds are accumulating share classes, so the NAV per share already includes reinvested dividends. The reference portfolio for relative VaR is the fund's benchmark index, from the same file. iShares publishes a NAV on some days when the index is not calculated; those days, and the day after each, are left out of the benchmark's returns so every return covers one dealing day.

## Sources

| Input | Source |
|---|---|
| Holdings | The daily holdings on each fund's page on [ishares.com](https://www.ishares.com/ch/individual/en/products/253741/ishares-nasdaq-100-ucits-etf), read from the data behind the holdings table and written out in the layout of iShares' holdings CSV |
| NAV history and benchmark | The fund data file on the same page ("Download"), an XML spreadsheet with the NAV per share for every dealing day since launch and the benchmark index on the same days. Files from before December 2026 have these in one Historical sheet; newer ones have a Historical NAVs sheet and a Growth of Hypothetical 10,000 sheet, which the reader joins on the date |
| Fund details | The same file's Overview sheet: benchmark, administrator, depositary, share class |
| Deposits and OTC counterparties | A CSV you supply. Public holdings files don't name the bank that holds the cash or the derivative counterparties |
| Rules | [UCITS Directive 2009/65/EC](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:32009L0065), Articles 52 and 53; CESR's Guidelines on Risk Measurement and the Calculation of Global Exposure and Counterparty Risk for UCITS (CESR/10-788) |

Downloads are kept as received in `data/cache`, so a second run the same day works offline. The saved holdings files in `data/samples` are exactly as iShares sent them. The saved histories are the Historical sheet's rows from January 3, 2023 on, with every value as published.

## What it leaves out

- Holdings come from the fund's published file, which can lag the administrator's books by a day.
- Cash, FX and futures lines are not counted toward issuer limits, and derivatives are not looked through to their underlyings.
- Issuers are grouped by name and a small ticker map. The directive treats companies in the same group as one body for some limits; this version does not.
- The deposit, OTC and combined checks need a counterparty file, so they don't run on public data alone.
- The combined 20% test runs for standard UCITS only. How it interacts with the raised index-tracker limits depends on national rules and the fund's own policy.
- VaR is measured on the fund's NAV history, not by repricing today's holdings. Most plain equity ETFs, these two included, measure global exposure with the commitment approach. The VaR checks run on them here to show the method.
- National rules and a fund's prospectus can be stricter than the directive. This is a portfolio project, not compliance software.

## Tests

```bash
pytest
```

197 tests, all offline: each rule at and around its limits, the VaR and backtest statistics against hand-worked values, a check that the rolling forecast never uses the day it forecasts, the readers for iShares' CSV and holdings feed and both layouts of its spreadsheet, the downloads falling back and trying again, and end-to-end runs on both funds' saved files.

---

Sanjay Nair, CFA · [sswnair.github.io](https://sswnair.github.io)
