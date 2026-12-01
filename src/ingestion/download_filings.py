"""Download 10-K (and optionally 10-Q) filings for every company in config.COMPANIES.

    python -m src.ingestion.download_filings                       # all companies, 10-Ks in fy_wanted
    python -m src.ingestion.download_filings --tickers QCOM,NVDA
    python -m src.ingestion.download_filings --include-10q --min-fy 2024   # add recent 10-Qs too
    python -m src.ingestion.download_filings --dry-run              # list what WOULD be downloaded

No login or API key: the SEC only asks for a descriptive User-Agent with a contact.
Set SEC_USER_AGENT in your .env. The SEC allows ~10 requests/second; we use ~5.

Older filings (before roughly the last 1,000 filings) are not in `filings.recent`; the
submissions JSON lists extra pages under `filings.files`, which this script also reads.
"""

import argparse
import json
import re
import time

import requests

from src.config import COMPANIES, DEFAULT_TICKERS, SEC_HEADERS, raw_dir
from src.ingestion.fiscal import fiscal_info

SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
EXTRA_URL = "https://data.sec.gov/submissions/{name}"
DELAY = 0.2


def _get(url, session, **kw):
    time.sleep(DELAY)
    resp = session.get(url, headers=SEC_HEADERS, timeout=kw.pop("timeout", 30), **kw)
    resp.raise_for_status()
    return resp


def _rows(block, forms):
    out = []
    for i, form in enumerate(block["form"]):
        if form in forms:
            out.append({
                "form": form,
                "filing_date": block["filingDate"][i],
                "report_date": block["reportDate"][i],
                "accession_number": block["accessionNumber"][i],
                "primary_document": block["primaryDocument"][i],
            })
    return out


def check_company_name(ticker, submissions):
    """Warn if the CIK in config.py does not point at the company we expect."""
    got = re.sub(r"[^a-z0-9 ]", "", submissions.get("name", "").lower())
    want = COMPANIES[ticker]["short"].lower()
    if want.split()[0] not in got:
        print(f"  WARNING: CIK for {ticker} returned '{submissions.get('name')}', expected something like "
              f"'{COMPANIES[ticker]['name']}'. Fix the CIK in src/config.py.")


def get_filings(ticker, forms=("10-K",), session=None):
    """Every filing of the given forms for a company, newest first, incl. older pages."""
    session = session or requests.Session()
    data = _get(SUBMISSIONS_URL.format(cik=COMPANIES[ticker]["cik"]), session).json()
    check_company_name(ticker, data)

    filings = _rows(data["filings"]["recent"], forms)
    for extra in data["filings"].get("files", []):
        page = _get(EXTRA_URL.format(name=extra["name"]), session).json()
        filings += _rows(page, forms)

    for f in filings:
        f["fiscal_year"], f["fiscal_period"] = fiscal_info(f["report_date"], f["form"], ticker)
    return filings


def select(filings, ticker, include_10q=False, min_fy=None):
    """10-Ks for the fiscal years in config (fy_wanted); 10-Qs only if asked, from min_fy on."""
    wanted = set(COMPANIES[ticker]["fy_wanted"])
    chosen = {}
    for f in filings:
        if f["form"] == "10-K" and f["fiscal_year"] in wanted:
            key = (f["form"], f["fiscal_year"])
        elif f["form"] == "10-Q" and include_10q and f["fiscal_year"] and f["fiscal_year"] >= (min_fy or 0):
            key = (f["form"], f["fiscal_year"], f["fiscal_period"])
        else:
            continue
        # a 10-K/A would have a different form string, so duplicates here are rare;
        # keep the earliest filing for a key
        if key not in chosen or f["filing_date"] < chosen[key]["filing_date"]:
            chosen[key] = f
    return sorted(chosen.values(), key=lambda f: f["filing_date"])


def build_filing_url(ticker, filing):
    accession = filing["accession_number"].replace("-", "")
    return (f"https://www.sec.gov/Archives/edgar/data/{int(COMPANIES[ticker]['cik'])}/"
            f"{accession}/{filing['primary_document']}")


def filename_for(filing):
    return f"{filing['filing_date']}_{filing['form']}_{filing['accession_number'].replace('-', '')}.html"


def download_filing(ticker, filing, session):
    out = raw_dir(ticker) / filename_for(filing)
    if out.exists() and out.stat().st_size > 10_000:
        print(f"  have {out.name}")
        return out
    resp = _get(build_filing_url(ticker, filing), session, timeout=90)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(resp.text, encoding="utf-8")
    print(f"  downloaded {out.name} (FY{filing['fiscal_year']} {filing['form']})")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default=",".join(DEFAULT_TICKERS))
    ap.add_argument("--include-10q", action="store_true")
    ap.add_argument("--min-fy", type=int, default=2024, help="earliest fiscal year for 10-Qs")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    session = requests.Session()
    for ticker in [t.strip().upper() for t in args.tickers.split(",") if t.strip()]:
        print(f"{ticker} ({COMPANIES[ticker]['name']})")
        try:
            filings = select(get_filings(ticker, ("10-K", "10-Q") if args.include_10q else ("10-K",), session),
                             ticker, args.include_10q, args.min_fy)
        except requests.RequestException as exc:
            print(f"  could not list filings: {exc}")
            continue

        have = {f["fiscal_year"] for f in filings if f["form"] == "10-K"}
        missing = sorted(set(COMPANIES[ticker]["fy_wanted"]) - have)
        if missing:
            print(f"  NOTE: no 10-K found for fiscal years {missing}")

        if args.dry_run:
            for f in filings:
                print(f"  would get {f['form']} FY{f['fiscal_year']} {f['fiscal_period']} filed {f['filing_date']}")
            continue

        raw_dir(ticker).mkdir(parents=True, exist_ok=True)
        (raw_dir(ticker) / "filings.json").write_text(json.dumps(filings, indent=2), encoding="utf-8")
        for f in filings:
            try:
                download_filing(ticker, f, session)
            except requests.RequestException as exc:
                print(f"  FAILED {f['accession_number']}: {exc}")


if __name__ == "__main__":
    main()
