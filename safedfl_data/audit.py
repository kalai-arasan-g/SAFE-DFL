"""Data checks and the coverage audit (methodology Section 3.7)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def traded_value_units(daily: pd.DataFrame) -> pd.DataFrame:
    """Median of traded_value / (volume x close) by year.

    Traded value in rupees should give a ratio close to 1 (average trade price / close).
    A ratio near 1e-5 or 1e-7 would mean values in lakhs or crores.
    """
    d = daily[(daily["volume"] > 0) & (daily["close"] > 0) & (daily["traded_value"] > 0)]
    ratio = d["traded_value"] / (d["volume"] * d["close"])
    out = ratio.groupby(d["date"].dt.year).median().rename("median_ratio").to_frame()
    lg = np.log10(out["median_ratio"])
    power = np.round(lg)
    # rescale only a clear power-of-ten error (e.g. lakhs = 1e-5, crores = 1e-7); otherwise flag
    clear = (power != 0) & (np.abs(lg - power) < 0.3)
    out["scale_fix"] = np.where(clear, 10.0 ** (-power), 1.0)
    out["status"] = np.where(power == 0, "ok", np.where(clear, "rescaled", "UNEXPECTED: check"))
    return out


def fix_traded_value_units(daily: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    fix = daily["date"].dt.year.map(units["scale_fix"]).fillna(1.0)
    out = daily.copy()
    out["traded_value"] = out["traded_value"] * fix
    return out


def coverage_audit(daily, rets, mismatches, ca, events, ca_log, unexplained, links, exits,
                   panel, U) -> pd.DataFrame:
    """One row per calendar year with the coverage statistics of methodology Section 3.7."""
    years = sorted(daily["date"].dt.year.unique())
    tab = pd.DataFrame(index=pd.Index(years, name="year"))
    days = pd.Series(daily["date"].unique())
    tab["trading_days"] = days.dt.year.value_counts()
    wk = pd.Series(pd.bdate_range(f"{years[0]}-01-01", f"{years[-1]}-12-31"))
    tab["weekdays_without_file"] = wk.dt.year.value_counts() - tab["trading_days"]
    per_day = daily.groupby("date").size()
    tab["securities_per_day"] = per_day.groupby(per_day.index.year).mean().round(0)
    tab["share_rows_with_isin"] = daily["isin"].notna().groupby(daily["date"].dt.year).mean().round(3)
    tab["share_rows_with_trades"] = daily["n_trades"].notna().groupby(daily["date"].dt.year).mean().round(3)
    mm = pd.Series([pd.Timestamp(m[0].split(".")[0]).year for m in mismatches if str(m[0])[:4].isdigit()])
    tab["files_excluded"] = mm.value_counts() if len(mm) else 0
    if len(ca):
        tab["ca_records"] = ca["ex_date"].dt.year.value_counts()
    if len(events):
        e = events.dropna(subset=["ex_date"])
        for t in ["dividend", "split", "bonus", "rights", "scheme"]:
            tab[f"ca_{t}"] = e.loc[e["type"] == t, "ex_date"].dt.year.value_counts()
        tab["ca_unmatched_to_prices"] = e.loc[e["sid"].isna(), "ex_date"].dt.year.value_counts()
    if ca_log is not None and len(ca_log):
        y = pd.to_datetime(ca_log["date"]).dt.year
        tab["dividends_added"] = (ca_log["action"] == "dividend added").groupby(y).sum()
        tab["factors_verified"] = (ca_log["action"] == "factor verified").groupby(y).sum()
        tab["factors_corrected"] = (ca_log["action"] == "factor corrected").groupby(y).sum()
    if unexplained is not None and len(unexplained):
        tab["unexplained_adjustments"] = unexplained["date"].dt.year.value_counts()
    if links is not None and len(links):
        tab["symbol_links"] = pd.to_datetime(links["date"]).dt.year.value_counts()
    if exits is not None and len(exits):
        y = exits["last_date"].dt.year
        for t in sorted(exits["exit_type"].unique()):
            tab[f"exits_{t}"] = (exits["exit_type"] == t).groupby(y).sum()
    if panel is not None:
        p = panel.copy(); p["year"] = p["month"].dt.year
        tab["stock_months"] = p.groupby("year").size()
        tab["no_trade_months"] = p.groupby("year")["no_trade"].sum() if "no_trade" in p else 0
    if U is not None:
        tab["universe_months_with_500"] = (U.groupby("month").size() >= 500).groupby(
            U.groupby("month").size().index.year).sum()
    return tab.fillna(0)
