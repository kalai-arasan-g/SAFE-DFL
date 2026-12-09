"""Special trading sessions missing from the download (weekend or holiday sessions).

NSE sometimes trades on a weekend or holiday: Union Budget days falling on a Saturday or
Sunday, Diwali Muhurat sessions, and occasional Saturday sessions (e.g. disaster-recovery
test sessions). The Step 1 downloader requested weekdays only, so such sessions were missed.
On the next trading day the exchange's previous close refers to the special session, so
almost every stock shows a price "adjustment" relative to the last close we have.

find_gap_dates   - dates on which a large share of stocks shows an unexplained adjustment
session_candidates - calendar dates between the previous file and each gap date
download_dates   - try to download those dates (any date, weekend or not)
bridge_gaps      - for gaps that remain, measure the return from the last available close,
                   so the special session's price move is not lost
"""
from __future__ import annotations

import time
from datetime import date

import numpy as np
import pandas as pd

from .bhavcopy import BhavcopyConfig, file_url, raw_path


def find_gap_dates(unexplained: pd.DataFrame, rets: pd.DataFrame, share: float = 0.3) -> pd.DataFrame:
    per_day = unexplained.groupby("date").size()
    n = rets.groupby("date").size().reindex(per_day.index)
    out = pd.DataFrame({"n_adjusted": per_day, "n_stocks": n, "share": per_day / n})
    return out[out["share"] > share].sort_index()


def session_candidates(gap_dates, file_dates) -> pd.DataFrame:
    """For each gap date, the calendar dates after the previous file date and before the gap."""
    fd = pd.DatetimeIndex(sorted(pd.to_datetime(pd.Series(file_dates).unique())))
    rows = []
    for g in pd.to_datetime(pd.Series(gap_dates)):
        prev = fd[fd < g]
        if len(prev) == 0:
            continue
        for d in pd.date_range(prev[-1] + pd.Timedelta(days=1), g - pd.Timedelta(days=1)):
            rows.append({"gap_date": g, "candidate": d})
    return pd.DataFrame(rows, columns=["gap_date", "candidate"])


def download_dates(dates, cfg: BhavcopyConfig, session=None, log=print) -> dict:
    import requests
    session = session or requests.Session()
    session.headers.update(dict(cfg.headers))
    status = {"downloaded": [], "cached": [], "not_found": [], "failed": []}
    for d in sorted(set(pd.to_datetime(pd.Series(dates)).dt.date)):
        path = raw_path(d, cfg)
        if path.exists():
            status["cached"].append(d.isoformat())
            continue
        try:
            r = session.get(file_url(d, cfg), timeout=cfg.timeout)
            if r.status_code == 200 and r.content[:2] == b"PK":
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(r.content)
                status["downloaded"].append(d.isoformat())
            elif r.status_code == 404:
                status["not_found"].append(d.isoformat())
            else:
                status["failed"].append((d.isoformat(), r.status_code))
        except Exception as exc:
            status["failed"].append((d.isoformat(), repr(exc)[:80]))
        time.sleep(cfg.pause_seconds)
    log(f"downloaded={len(status['downloaded'])} cached={len(status['cached'])} "
        f"not_found={len(status['not_found'])} failed={len(status['failed'])}")
    return status


def bridge_gaps(rets: pd.DataFrame, gap_dates) -> pd.DataFrame:
    """On remaining gap dates, use close / last available close - 1 (plus any dividend),
    except where a corporate action was applied that day."""
    r = rets.sort_values(["sid", "date"]).copy()
    lag = r.groupby("sid")["close"].shift(1)
    gd = set(pd.to_datetime(pd.Series(gap_dates)))
    flag = r["ca_flag"] if "ca_flag" in r.columns else pd.Series("", index=r.index)
    mask = r["date"].isin(gd) & (flag.fillna("") == "") & (lag > 0)
    div = r["dividend"] if "dividend" in r.columns else 0.0
    r.loc[mask, "ret"] = ((r["close"] + div) / lag - 1.0)[mask]
    if "ca_flag" in r.columns:
        r.loc[mask, "ca_flag"] = "gap bridged"
    return r
