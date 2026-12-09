"""Download and parse NSE capital-market bhavcopy files (free, public archives).

Two file formats exist:
  * legacy  (up to 5 July 2024):  cm{DD}{MON}{YYYY}bhav.csv.zip
  * UDiFF   (from 8 July 2024):   BhavCopy_NSE_CM_0_0_0_{YYYYMMDD}_F_0000.csv.zip

Both are normalised to one schema:
  date, symbol, series, isin, open, high, low, close, last, prev_close,
  volume, traded_value, n_trades

URL templates and the format cut-over date are configurable: NSE has moved its archives
before, so verify them on your first download (see README).
"""
from __future__ import annotations

import io
import time
import zipfile
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

SCHEMA = ["date", "symbol", "series", "isin", "open", "high", "low", "close", "last",
          "prev_close", "volume", "traded_value", "n_trades"]

LEGACY_COLS = {"SYMBOL": "symbol", "SERIES": "series", "ISIN": "isin", "OPEN": "open",
               "HIGH": "high", "LOW": "low", "CLOSE": "close", "LAST": "last",
               "PREVCLOSE": "prev_close", "TOTTRDQTY": "volume", "TOTTRDVAL": "traded_value",
               "TOTALTRADES": "n_trades", "TIMESTAMP": "date"}

UDIFF_COLS = {"TckrSymb": "symbol", "SctySrs": "series", "ISIN": "isin", "OpnPric": "open",
              "HghPric": "high", "LwPric": "low", "ClsPric": "close", "LastPric": "last",
              "PrvsClsgPric": "prev_close", "TtlTradgVol": "volume", "TtlTrfVal": "traded_value",
              "TtlNbOfTxsExctd": "n_trades", "TradDt": "date"}


@dataclass
class BhavcopyConfig:
    legacy_url: str = ("https://archives.nseindia.com/content/historical/EQUITIES/"
                       "{yyyy}/{mon}/cm{dd}{mon}{yyyy}bhav.csv.zip")
    udiff_url: str = ("https://nsearchives.nseindia.com/content/cm/"
                      "BhavCopy_NSE_CM_0_0_0_{yyyymmdd}_F_0000.csv.zip")
    udiff_start: date = date(2024, 7, 8)
    raw_dir: Path = Path("data/raw/bhavcopy")
    pause_seconds: float = 1.0          # be polite to the exchange servers
    timeout: int = 30
    headers: tuple = (("User-Agent", "Mozilla/5.0 (research data download)"),
                      ("Accept", "*/*"), ("Referer", "https://www.nseindia.com/"))


def file_url(d: date, cfg: BhavcopyConfig) -> str:
    if d >= cfg.udiff_start:
        return cfg.udiff_url.format(yyyymmdd=d.strftime("%Y%m%d"))
    mon = d.strftime("%b").upper()
    return cfg.legacy_url.format(yyyy=d.year, mon=mon, dd=d.strftime("%d"))


def raw_path(d: date, cfg: BhavcopyConfig) -> Path:
    return cfg.raw_dir / str(d.year) / f"{d.isoformat()}.csv.zip"


def download_range(start: date, end: date, cfg: BhavcopyConfig | None = None,
                   session=None, log=print) -> dict:
    """Download all weekday files in [start, end] that are not already cached.

    Returns a summary {downloaded, cached, missing, failed}. A 404 on a weekday is normal
    (exchange holiday) and is recorded as 'missing'; the coverage audit compares the
    missing dates with the trading calendar.
    """
    import requests
    cfg = cfg or BhavcopyConfig()
    session = session or requests.Session()
    session.headers.update(dict(cfg.headers))
    summary = {"downloaded": 0, "cached": 0, "missing": [], "failed": []}
    d = start
    while d <= end:
        if d.weekday() < 5:
            path = raw_path(d, cfg)
            if path.exists():
                summary["cached"] += 1
            else:
                try:
                    r = session.get(file_url(d, cfg), timeout=cfg.timeout)
                    if r.status_code == 200 and r.content[:2] == b"PK":
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(r.content)
                        summary["downloaded"] += 1
                    elif r.status_code == 404:
                        summary["missing"].append(d.isoformat())
                    else:
                        summary["failed"].append((d.isoformat(), r.status_code))
                except Exception as exc:  # network errors: record and continue
                    summary["failed"].append((d.isoformat(), repr(exc)))
                time.sleep(cfg.pause_seconds)
        d += timedelta(days=1)
    log(f"downloaded={summary['downloaded']} cached={summary['cached']} "
        f"missing={len(summary['missing'])} failed={len(summary['failed'])}")
    return summary


DATE_MISMATCHES: list = []   # files whose internal date disagrees with the file-name date


def _parse_internal_dates(raw: pd.Series) -> pd.Series:
    """Parse the date column inside a file. Formats vary across the archive
    (e.g. 13-JUL-2020, 13-Jul-20, 2024-07-08), so several formats are tried."""
    raw = raw.astype(str).str.strip()
    for fmt in ("%Y-%m-%d", "%d-%b-%Y", "%d-%b-%y", "%d-%m-%Y", "%d/%m/%Y"):
        parsed = pd.to_datetime(raw, format=fmt, errors="coerce")
        if parsed.notna().all():
            return parsed
    return pd.to_datetime(raw, format="mixed", dayfirst=True, errors="coerce")


def parse_file(path: Path) -> pd.DataFrame:
    """Parse one zipped bhavcopy (either format) into the common schema.

    The trading date is taken from the file name (YYYY-MM-DD.csv.zip), which the downloader
    sets from the requested date. The date inside the file is only used as a check; any
    disagreement is recorded in DATA_MISMATCHES for the coverage audit.
    """
    with zipfile.ZipFile(path) as zf:
        name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        df = pd.read_csv(io.BytesIO(zf.read(name)), dtype=str)
    file_date = pd.Timestamp(Path(path).name.split(".")[0])
    out = normalise(df, file_date)
    if "_internal_date" in out.columns:
        internal = out.pop("_internal_date")
        if internal.notna().any() and (internal.dropna() != file_date).any():
            DATE_MISMATCHES.append((Path(path).name, str(internal.dropna().iloc[0].date())))
    return out[SCHEMA]


def normalise(df: pd.DataFrame, file_date=None) -> pd.DataFrame:
    df = df.rename(columns=lambda c: c.strip())
    if "TckrSymb" in df.columns:                       # UDiFF
        if "FinInstrmTp" in df.columns:
            df = df[df["FinInstrmTp"].str.strip() == "STK"]
        df = df.rename(columns=UDIFF_COLS)
    elif "SYMBOL" in df.columns:                       # legacy
        df = df.rename(columns=LEGACY_COLS)
    else:
        raise ValueError(f"Unrecognised bhavcopy columns: {list(df.columns)[:8]}")
    internal = _parse_internal_dates(df["date"]) if "date" in df.columns else None
    if file_date is not None:
        dates = pd.Series(pd.Timestamp(file_date), index=df.index)
    elif internal is not None:
        dates = internal
    else:
        raise ValueError("No date available")
    out = pd.DataFrame({"date": dates.values})
    for col in ["symbol", "series", "isin"]:
        out[col] = df[col].str.strip().values if col in df.columns else pd.NA   # early files lack ISIN
    for col in ["open", "high", "low", "close", "last", "prev_close", "volume",
                "traded_value", "n_trades"]:
        out[col] = (pd.to_numeric(df[col].values, errors="coerce") if col in df.columns
                    else float("nan"))
    if internal is not None and file_date is not None:
        out["_internal_date"] = internal.values
        return out.reset_index(drop=True)
    return out[SCHEMA].reset_index(drop=True)


def _parse_year(files, equity_series, drop_date_mismatches):
    frames, mism = [], []
    for p in files:
        n0 = len(DATE_MISMATCHES)
        try:
            f = parse_file(p)
        except Exception as exc:                      # unreadable file: record, skip
            mism.append((Path(p).name, f"PARSE ERROR {exc!r}"[:120]))
            continue
        if len(DATE_MISMATCHES) > n0:
            mism.append(DATE_MISMATCHES[-1])
            if drop_date_mismatches:
                continue
        frames.append(f[f["series"].isin(equity_series)])
    return frames, mism


def build_daily_table(cfg: BhavcopyConfig | None = None, out_path: Path | None = None,
                      equity_series=("EQ", "BE", "BZ"), drop_date_mismatches: bool = True,
                      cache_dir: Path | None = None, workers: int = 16,
                      years: list | None = None) -> pd.DataFrame:
    """Parse every cached file into one daily table of equity series.

    Speed: files are read in parallel threads (reading from Google Drive is slow file by file),
    and each year is cached as one parquet file in cache_dir, so later runs only read the cache.
    A year's cache is rebuilt automatically when its number of raw files changes.

    Files whose internal date differs from the requested date are excluded by default: the
    archive sometimes returns the previous day's file for a holiday, which would otherwise
    appear as an extra trading day with repeated prices.
    """
    import json
    from concurrent.futures import ThreadPoolExecutor
    cfg = cfg or BhavcopyConfig()
    DATE_MISMATCHES.clear()
    year_dirs = sorted(d for d in cfg.raw_dir.iterdir() if d.is_dir() and d.name.isdigit())
    if years is not None:
        year_dirs = [d for d in year_dirs if int(d.name) in set(years)]
    out, all_mism = [], []
    for ydir in year_dirs:
        files = sorted(ydir.glob("*.csv.zip"))
        cache = meta = None
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache, meta = cache_dir / f"daily_{ydir.name}.parquet", cache_dir / f"daily_{ydir.name}.json"
            if cache.exists() and meta.exists():
                m = json.loads(meta.read_text())
                if m.get("n_files") == len(files) and m.get("drop") == drop_date_mismatches:
                    out.append(pd.read_parquet(cache)); all_mism += [tuple(x) for x in m["mismatches"]]
                    print(f"{ydir.name}: {len(files)} files (cached)")
                    continue
        chunks = [files[k::workers] for k in range(workers)]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(lambda c: _parse_year(c, equity_series, drop_date_mismatches), chunks))
        frames = [f for fr, _ in results for f in fr]
        mism = [m for _, ms in results for m in ms]
        ydf = (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=SCHEMA))
        ydf = ydf.sort_values(["date", "symbol"]).reset_index(drop=True)
        if cache is not None:
            ydf.to_parquet(cache, index=False)
            meta.write_text(json.dumps({"n_files": len(files), "drop": drop_date_mismatches,
                                        "mismatches": mism}))
        out.append(ydf); all_mism += mism
        print(f"{ydir.name}: {len(files)} files parsed, {len(ydf):,} rows, {len(mism)} flagged")
    DATE_MISMATCHES[:] = all_mism
    daily = pd.concat(out, ignore_index=True)
    for c in ["symbol", "series", "isin"]:
        daily[c] = daily[c].astype("string")
    if all_mism:
        action = "excluded" if drop_date_mismatches else "kept, with the file-name date"
        print(f"Note: {len(all_mism)} files had an internal date different from their file date "
              f"or could not be parsed, and were {action}. Inspect: bhavcopy.DATE_MISMATCHES")
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        daily.to_parquet(out_path, index=False)
    return daily
