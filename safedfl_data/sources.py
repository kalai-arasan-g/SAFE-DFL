"""Free external sources for Step 3: FRED macro series and NSE industry classification.

FRED (Federal Reserve Bank of St. Louis) serves each series as a CSV file without an API key:
  DEXINUS          Indian rupees per US dollar, daily
  DCOILBRENTEU     Brent crude oil price (US$/barrel), daily (source: US EIA)
  INDIRLTLT01STM   India 10-year government bond yield, monthly (OECD)
  INDIR3TIB01STM   India 3-month interbank rate, monthly (OECD) - short-rate proxy
  INTGSBINM193N    India government bond yield, monthly (IMF IFS), 1960 to May 2017 - joined
                   to the OECD 10-year series, which starts only in December 2011
  IRSTCI01INM156N  India call money rate, monthly (OECD) - fallback short rate
A 91-day T-bill series saved manually from RBI (Database on Indian Economy) can replace the
short-rate proxy: save it as data/raw/macro/tbill_91d.csv with columns date, value (percent).

NSE industry classification: the constituent lists of the Nifty 500, Nifty Microcap 250 and
Nifty Total Market indices have an Industry column. They describe current constituents only,
so the classification is applied backwards (methodology Section 3.4).
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import pandas as pd

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
FRED_SERIES = {"inr_usd": "DEXINUS", "brent": "DCOILBRENTEU", "gsec10": "INDIRLTLT01STM",
               "gsec10_imf": "INTGSBINM193N", "short_rate": "INDIR3TIB01STM", "call_rate": "IRSTCI01INM156N"}

# IIMA Fama-French-momentum data library (Agarwalla, Jacob and Varma): monthly factors with RF,
# the monthly return on 91-day Treasury bills (percent), from October 1993.
IIMA_URL = ("https://faculty.iima.ac.in/iffm/Indian-Fama-French-Momentum/DATA/"
            "{release}_FourFactors_and_Market_Returns_Monthly_SurvivorshipBiasAdjusted.csv")

INDEX_LISTS = ["ind_nifty500list.csv", "ind_niftymicrocap250_list.csv", "ind_niftytotalmarket_list.csv"]
INDEX_LIST_BASES = ["https://nsearchives.nseindia.com/content/indices/",
                    "https://www.niftyindices.com/IndexConstituent/",
                    "https://archives.nseindia.com/content/indices/"]


def download_fred(out_dir: Path, series: dict | None = None, session=None, log=print) -> dict:
    import requests
    out_dir.mkdir(parents=True, exist_ok=True)
    session = session or requests.Session()
    session.headers.setdefault("User-Agent", "Mozilla/5.0 (research data download)")
    status = {}
    for name, sid in (series or FRED_SERIES).items():
        try:
            r = session.get(FRED_URL.format(sid=sid), timeout=60)
            ok = r.status_code == 200 and r.text[:200].upper().count(sid.upper()) > 0
            if ok:
                (out_dir / f"{name}.csv").write_text(r.text)
                status[name] = f"ok ({len(r.text.splitlines()) - 1} rows)"
            else:
                status[name] = f"HTTP {r.status_code}"
        except Exception as exc:
            status[name] = repr(exc)[:100]
        log(f"{name} ({sid}): {status[name]}")
    return status


def load_series(path: Path) -> pd.Series:
    """Read a two-column CSV (date, value); FRED marks missing values with '.'."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    date_col = next(c for c in df.columns if re.search(r"date|observation", c, re.I))
    val_col = next(c for c in df.columns if c != date_col)
    s = pd.Series(pd.to_numeric(df[val_col], errors="coerce").values,
                  index=pd.to_datetime(df[date_col], format="mixed", dayfirst=False, errors="coerce"))
    return s.dropna().sort_index()


def download_index_lists(out_dir: Path, session=None, log=print) -> dict:
    import requests
    out_dir.mkdir(parents=True, exist_ok=True)
    session = session or requests.Session()
    session.headers.setdefault("User-Agent", "Mozilla/5.0 (research data download)")
    status = {}
    for name in INDEX_LISTS:
        status[name] = "not found"
        for base in INDEX_LIST_BASES:
            try:
                r = session.get(base + name, timeout=60)
                if r.status_code == 200 and "industry" in r.text[:500].lower():
                    (out_dir / name).write_text(r.text)
                    status[name] = f"ok from {base}"
                    break
            except Exception:
                continue
        log(f"{name}: {status[name]}")
    return status


def load_industry(ref_dir: Path) -> pd.DataFrame:
    """Combine all index constituent lists in ref_dir into symbol, isin, industry."""
    frames = []
    for p in sorted(Path(ref_dir).glob("ind_*.csv")):
        df = pd.read_csv(p, dtype=str)
        cols = {c: re.sub(r"[^a-z]", "", c.lower()) for c in df.columns}
        get = lambda key: next((c for c, n in cols.items() if key in n), None)
        sym, isin, ind = get("symbol"), get("isin"), get("industry")
        if sym and ind:
            frames.append(pd.DataFrame({"symbol": df[sym].str.strip(),
                                        "isin": df[isin].str.strip() if isin else pd.NA,
                                        "industry": df[ind].str.strip()}))
    if not frames:
        return pd.DataFrame(columns=["symbol", "isin", "industry"])
    return pd.concat(frames, ignore_index=True).drop_duplicates("symbol").reset_index(drop=True)


# ----------------------------------------------------------------------------- BSE list of securities (optional)
BSE_HELP = """BSE list of securities (optional, free, manual download):
  1. Open https://www.bseindia.com/corporates/List_Scrips.html
  2. Segment: Equity T+1 (or Equity); Status: choose 'Delisted' and click Submit, then the
     download icon; repeat for 'Active' and 'Suspended'.
  3. Save the CSV files in data/raw/reference/ with names starting 'bse_'
     (e.g. bse_active.csv, bse_delisted.csv, bse_suspended.csv)."""


ISIN_RE = re.compile(r"^IN[A-Z0-9]{10}$")
BSE_INDUSTRY_COLS = ["industrynewname", "industry", "isubgroupname", "igroupname", "sectorname"]


def _norm(c: str) -> str:
    return re.sub(r"[^a-z]", "", str(c).lower())


def _read_bse_file(p: Path) -> tuple[list, list]:
    """Header and rows of one BSE file, tolerant of unquoted commas in names and trailing commas."""
    import csv
    text = p.read_bytes().decode("utf-8-sig", errors="replace")
    rows = [r for r in csv.reader(io.StringIO(text)) if any(x.strip() for x in r)]
    if not rows:
        return [], []
    header = [h.strip() for h in rows[0]]
    while header and header[-1] == "":
        header.pop()
    return header, rows[1:]


def load_bse_list(ref_dir: Path, log=None) -> pd.DataFrame:
    """Combine BSE list-of-securities files (bse_*.csv) into isin, symbol, bse_industry.

    Column names vary between BSE downloads and some rows have extra fields (unquoted commas in
    company names), so each row's ISIN is found by its pattern and the other fields are read at
    the same offset from it. The most detailed non-empty industry column is used."""
    frames = []
    for p in sorted(Path(ref_dir).glob("bse_*.csv")):
        header, rows = _read_bse_file(p)
        norm = [_norm(h) for h in header]
        isin_col = next((i for i, n in enumerate(norm) if n in ("isinno", "isin", "isincode")), None)
        sym_col = next((i for i, n in enumerate(norm) if n in ("securityid", "scripid", "symbol")), None)
        ind_cols = [norm.index(k) for k in BSE_INDUSTRY_COLS if k in norm]
        recs = []
        if isin_col is not None and ind_cols:
            for r in rows:
                r = [x.strip() for x in r]
                pos = next((i for i, x in enumerate(r) if ISIN_RE.match(x)), None)
                if pos is None:
                    continue
                off = pos - isin_col
                get = lambda i: r[i + off] if 0 <= i + off < len(r) else ""
                ind = next((get(i) for i in ind_cols if get(i) not in ("", "-", "NA")), "")
                if ind:
                    sym = get(sym_col) if (sym_col is not None and sym_col > isin_col) else \
                          (r[sym_col] if sym_col is not None and sym_col < len(r) else "")
                    recs.append((r[pos], sym, ind))
        if log:
            log(f"{p.name}: {len(rows):,} rows, {len(recs):,} with ISIN and industry"
                + ("" if recs else f" | columns: {header[:16]} | first row: {rows[0][:16] if rows else []}"))
        if recs:
            frames.append(pd.DataFrame(recs, columns=["isin", "symbol", "bse_industry"]))
    if not frames:
        return pd.DataFrame(columns=["isin", "symbol", "bse_industry"])
    return pd.concat(frames, ignore_index=True).drop_duplicates("isin").reset_index(drop=True)


def map_bse_industries(bse: pd.DataFrame, industry: pd.DataFrame, min_overlap: int = 3,
                       min_share: float = 0.5, overrides: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Map BSE industry names to NSE industry names using companies listed on both exchanges.

    Each BSE industry is mapped to the NSE industry most common among its companies that NSE
    labels, if at least min_overlap such companies exist and that NSE industry has at least
    min_share of them. An optional CSV (bse_industry, nse_industry) overrides the result.
    Returns (bse rows with an NSE-named 'industry' column, mapping table for review)."""
    nse = industry.dropna(subset=["isin"]).drop_duplicates("isin").set_index("isin")["industry"]
    both = bse.assign(nse=bse["isin"].map(nse)).dropna(subset=["nse"])
    rows = []
    for b, g in both.groupby("bse_industry"):
        vc = g["nse"].value_counts()
        rows.append({"bse_industry": b, "nse_industry": vc.index[0], "overlap": int(vc.sum()),
                     "share": round(vc.iloc[0] / vc.sum(), 2)})
    mapping = pd.DataFrame(rows, columns=["bse_industry", "nse_industry", "overlap", "share"])
    mapping["used"] = (mapping["overlap"] >= min_overlap) & (mapping["share"] >= min_share)
    if overrides is not None and Path(overrides).exists():
        ov = pd.read_csv(overrides, dtype=str).dropna()
        mapping = mapping[~mapping["bse_industry"].isin(ov["bse_industry"])]
        mapping = pd.concat([mapping, ov.assign(overlap=pd.NA, share=pd.NA, used=True)], ignore_index=True)
    m = mapping[mapping["used"]].set_index("bse_industry")["nse_industry"]
    out = bse.assign(industry=bse["bse_industry"].map(m))
    return out, mapping.sort_values(["used", "overlap"], ascending=[False, False]).reset_index(drop=True)


# ----------------------------------------------------------------------------- IIMA risk-free rate
def download_iima(out_dir: Path, releases=("2025-12",), session=None, log=print) -> str:
    """Save the IIMA monthly four-factor file (it includes RF) as iima_ff4_monthly.csv."""
    import requests
    out_dir.mkdir(parents=True, exist_ok=True)
    session = session or requests.Session()
    session.headers.setdefault("User-Agent", "Mozilla/5.0 (research data download)")
    for rel in releases:
        try:
            r = session.get(IIMA_URL.format(release=rel), timeout=60)
            if r.status_code == 200 and "RF" in r.text[:200]:
                (out_dir / "iima_ff4_monthly.csv").write_text(r.text)
                log(f"IIMA factors (release {rel}): ok ({len(r.text.splitlines()) - 1} months)")
                return "ok"
            log(f"IIMA release {rel}: HTTP {r.status_code}")
        except Exception as exc:
            log(f"IIMA release {rel}: {exc!r}"[:120])
    return "failed"


def load_iima_rf(path: Path) -> pd.Series:
    """Monthly risk-free return (decimal) indexed by month, from the IIMA file's RF column (percent)."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    rf = pd.to_numeric(df["RF"], errors="coerce") / 100.0
    out = pd.Series(rf.values, index=pd.PeriodIndex(df["Date"].astype(str).str[:7], freq="M"), name="rf")
    return out.dropna().sort_index()


def splice_monthly(recent: pd.Series, older: pd.Series, adjust: bool = True):
    """Join two monthly series measuring the same rate: `recent` where available, `older` before.
    If adjust, `older` is shifted by the mean difference over the overlap so the join has no step.
    Returns (spliced series indexed by month, diagnostics dict)."""
    to_m = lambda s: s.groupby(s.index.to_period("M")).mean() if not isinstance(s.index, pd.PeriodIndex) else s
    a, b = to_m(recent), to_m(older)
    ov = a.index.intersection(b.index)
    diff = float((a[ov] - b[ov]).mean()) if len(ov) else 0.0
    corr = float(a[ov].corr(b[ov])) if len(ov) > 2 else float("nan")
    b2 = b + diff if (adjust and len(ov)) else b
    out = a.combine_first(b2[b2.index < a.index.min()]) if len(a) else b2
    return out.sort_index(), {"overlap_months": len(ov), "mean_diff": round(diff, 3), "corr": round(corr, 3)}
