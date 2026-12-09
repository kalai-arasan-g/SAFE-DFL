"""Transaction-cost model (methodology Section 6 and Appendix C).

Cost of trading d (fraction of AUM) in stock i at month-end t:
    C_i(d) = (c_stat_t + s_i / 2) |d| + k_i |d|^{3/2},   k_i = Y * sigma_i * sqrt(AUM_t / ADV_i)

c_stat_t   statutory and exchange charges plus brokerage for a one-way trade, from the dated
           schedule below (buy-only charges are averaged over buy and sell);
s_i        bid-ask spread from the Corwin-Schultz (2012) high-low estimator over the past month;
sigma_i    daily return volatility (63 days); ADV_i average daily traded value (63 days).

AUM. A fixed rupee AUM is not comparable over time: Indian cash-market turnover grew roughly
fifty-fold between 2000 and 2025, so a fund of a given 2025 size would have been far too large to
trade the early-2000s market. AUM_t is therefore scaled with market liquidity:
    AUM_t = AUM_ref * M_t / M_ref,
where M_t is the trailing 12-month median of the investment universe's total daily traded value
and M_ref is the same quantity at the reference date (December 2025). AUM_ref = Rs 1,000 crore.
The fixed-rupee variant is reported as a capacity check.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CRORE = 1e7

# --------------------------------------------------------------------------- statutory schedule
# Rates per rupee traded, one side. 'verified' marks rates confirmed against official or primary
# sources while building this file; the others are documented assumptions to be checked against
# the sources named in Appendix C. Edit data/raw/reference/cost_schedule.csv to override.
SCHEDULE = [
    # component, effective from, rate, side, verified, note
    ("stt", "1990-01-01", 0.0, "both", True, "STT introduced 1 Oct 2004"),
    ("stt", "2004-10-01", 0.00075, "both", True, "Finance (No. 2) Act 2004: 0.075% delivery, buyer and seller"),
    ("stt", "2005-06-01", 0.0010, "both", True, "Finance Act 2005: 0.1%"),
    ("stt", "2006-06-01", 0.00125, "both", True, "Finance Act 2006: 0.125%"),
    ("stt", "2012-07-01", 0.0010, "both", True, "Finance Act 2012: 0.1% from 1 Jul 2012"),
    ("exchange", "1990-01-01", 0.000035, "both", False, "NSE cash-market transaction charge, approx. Rs 3.5 per lakh"),
    ("exchange", "2010-01-01", 0.0000325, "both", False, "approx. Rs 3.25 per lakh"),
    ("exchange", "2021-01-01", 0.0000345, "both", False, "approx. Rs 3.45 per lakh after the Dec 2020 revision"),
    ("exchange", "2024-04-01", 0.0000322, "both", True, "Rs 3.22 per lakh"),
    ("exchange", "2024-10-01", 0.0000297, "both", True, "Rs 2.97 per lakh, flat (SEBI circular of 1 Jul 2024)"),
    ("sebi_fee", "1990-01-01", 0.000001, "both", False, "approx. Rs 10 per crore"),
    ("stamp", "1990-01-01", 0.0001, "buy", False, "state stamp duty before Jul 2020; varied by state, approx. 0.01%"),
    ("stamp", "2020-07-01", 0.00015, "buy", True, "uniform 0.015% on delivery purchases (Indian Stamp Act amendment)"),
    ("tax_on_fees", "1990-01-01", 0.08, "fees", False, "service tax on brokerage and exchange charges"),
    ("tax_on_fees", "2004-09-10", 0.102, "fees", False, "service tax 10.2%"),
    ("tax_on_fees", "2006-04-18", 0.1224, "fees", False, "service tax 12.24%"),
    ("tax_on_fees", "2007-05-11", 0.1236, "fees", False, "service tax 12.36%"),
    ("tax_on_fees", "2009-02-24", 0.103, "fees", False, "service tax 10.3%"),
    ("tax_on_fees", "2012-04-01", 0.1236, "fees", False, "service tax 12.36%"),
    ("tax_on_fees", "2015-06-01", 0.14, "fees", False, "service tax 14%"),
    ("tax_on_fees", "2015-11-15", 0.145, "fees", False, "service tax 14.5% incl. Swachh Bharat cess"),
    ("tax_on_fees", "2016-06-01", 0.15, "fees", False, "service tax 15% incl. Krishi Kalyan cess"),
    ("tax_on_fees", "2017-07-01", 0.18, "fees", False, "GST 18%"),
    ("brokerage", "1990-01-01", 0.0005, "both", False, "assumption for an institutional investor: 5 bp; sensitivity 2-10 bp"),
]


def load_schedule(override: Path | None = None) -> pd.DataFrame:
    df = pd.DataFrame(SCHEDULE, columns=["component", "effective_from", "rate", "side", "verified", "note"])
    if override is not None and Path(override).exists():
        df = pd.read_csv(override)
    df["effective_from"] = pd.to_datetime(df["effective_from"])
    return df.sort_values(["component", "effective_from"]).reset_index(drop=True)


def rate_at(schedule: pd.DataFrame, component: str, date) -> float:
    s = schedule[(schedule["component"] == component) & (schedule["effective_from"] <= pd.Timestamp(date))]
    return float(s["rate"].iloc[-1]) if len(s) else 0.0


def c_stat(schedule: pd.DataFrame, date, brokerage: float | None = None) -> float:
    """One-way statutory + exchange + brokerage cost per rupee traded at `date`."""
    r = {c: rate_at(schedule, c, date) for c in schedule["component"].unique()}
    brok = r.get("brokerage", 0.0) if brokerage is None else brokerage
    fees = brok + r.get("exchange", 0.0) + r.get("sebi_fee", 0.0)
    return r.get("stt", 0.0) + r.get("stamp", 0.0) / 2.0 + fees + r.get("tax_on_fees", 0.0) * fees


# --------------------------------------------------------------------------- spreads
def corwin_schultz(daily: pd.DataFrame) -> pd.DataFrame:
    """Monthly Corwin-Schultz (2012) spread per stock: mean of the two-day estimates within the
    month, with a negative monthly mean set to zero (averaging before truncation is less biased
    than truncating each two-day estimate), and the overnight-return adjustment of their Section 3.
    Prices of the earlier day are put in the later day's units with adj_factor when present."""
    d = daily[["sid", "date", "high", "low", "close"] + (["adj_factor"] if "adj_factor" in daily else [])].copy()
    d = d[(d["high"] > 0) & (d["low"] > 0) & (d["high"] >= d["low"])].sort_values(["sid", "date"])
    g = d.groupby("sid", sort=False)
    adj = d["adj_factor"].fillna(1.0) if "adj_factor" in d else 1.0
    h0, l0, c0 = g["high"].shift(1) * adj, g["low"].shift(1) * adj, g["close"].shift(1) * adj
    h1, l1 = d["high"].copy(), d["low"].copy()
    # overnight adjustment: shift day-2 range so that it contains the day-1 close
    up = np.where(l1 > c0, l1 - c0, 0.0)
    dn = np.where(h1 < c0, c0 - h1, 0.0)
    h1a, l1a = h1 - up + dn, l1 - up + dn
    beta = np.log(h0 / l0) ** 2 + np.log(h1a / l1a) ** 2
    gam = np.log(np.maximum(h0, h1a) / np.minimum(l0, l1a)) ** 2
    k = 3.0 - 2.0 * np.sqrt(2.0)
    alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / k - np.sqrt(gam / k)
    s = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    d["cs"] = s
    d = d[np.isfinite(d["cs"])]
    d["month"] = d["date"].dt.to_period("M")
    out = d.groupby(["sid", "month"])["cs"].mean().clip(lower=0.0)
    return out.rename("spread").reset_index()


def spread_quality(daily: pd.DataFrame) -> pd.DataFrame:
    """Share of stock-days by year with usable high/low prices and with high == low."""
    d = daily[["date", "high", "low", "close"]].copy()
    d["year"] = d["date"].dt.year
    d["usable"] = (d["high"] > 0) & (d["low"] > 0) & (d["high"] >= d["low"])
    d["flat"] = d["usable"] & (d["high"] == d["low"])
    d["outside"] = d["usable"] & ((d["close"] > d["high"] * 1.0001) | (d["close"] < d["low"] * 0.9999))
    return d.groupby("year")[["usable", "flat", "outside"]].mean()


def fill_spreads(costs: pd.DataFrame, floor: float = 0.0005, default: float = 0.005) -> pd.DataFrame:
    """Replace zero or missing spread estimates. A zero monthly Corwin-Schultz estimate means the
    estimator failed (high volatility swamps the spread), not that trading was free. Rule, using
    month-t data only: the median of positive estimates among stocks of similar liquidity (ADV
    tercile) in the same month; if none, the default (50 bp); never below the floor (5 bp).
    Adds spread_filled (1 if replaced)."""
    c = costs.copy()
    bad = ~(c["spread"] > 0)
    c["adv_grp"] = c.groupby("month")["adv"].transform(lambda x: pd.qcut(x.rank(method="first"), 3, labels=False)
                                                       if x.notna().sum() >= 3 else 0)
    pos = c["spread"].where(c["spread"] > 0)
    med = pos.groupby([c["month"], c["adv_grp"]]).transform("median")
    c["spread_filled"] = bad.astype(np.int8)
    c["spread"] = np.where(bad, med.fillna(default), c["spread"])
    c["spread"] = c["spread"].clip(lower=floor)
    return c.drop(columns="adv_grp")


# --------------------------------------------------------------------------- per-stock inputs
def liquidity_inputs(daily: pd.DataFrame, trading_days: pd.Series) -> pd.DataFrame:
    """sigma (63-day daily return sd, ~3 months) and ADV (average daily traded value over the
    last 3 months, counting days without trades as zero) at each month-end."""
    d = daily[["sid", "date", "ret", "traded_value"]].copy()
    d["month"] = d["date"].dt.to_period("M")
    agg = d.groupby(["sid", "month"]).agg(tv=("traded_value", "sum"), r_s=("ret", "sum"),
                                          r_ss=("ret", lambda x: float((x ** 2).sum())), n=("ret", "count")).reset_index()
    agg = agg.sort_values(["sid", "month"])
    agg["td"] = agg["month"].map(trading_days).astype(float)
    g = agg.groupby("sid", sort=False)
    r3 = lambda c: g[c].transform(lambda x: x.rolling(3, min_periods=1).sum())
    tv3, td3, n3, s3, ss3 = r3("tv"), r3("td"), r3("n"), r3("r_s"), r3("r_ss")
    agg["adv"] = tv3 / td3
    var = (ss3 - s3 ** 2 / n3) / (n3 - 1)
    agg["sigma"] = np.where(n3 >= 20, np.sqrt(var.clip(lower=0)), np.nan)
    return agg[["sid", "month", "sigma", "adv"]]


def aum_path(universe_tv: pd.Series, aum_ref: float = 1000 * CRORE, ref_month=None, scaled: bool = True) -> pd.Series:
    """AUM by month. universe_tv: total daily traded value of the investment universe, median
    over each month (index: month). Scaled AUM uses the trailing 12-month median relative to
    ref_month (default: last month in the series)."""
    if not scaled:
        return pd.Series(aum_ref, index=universe_tv.index)
    m = universe_tv.sort_index().rolling(12, min_periods=6).median()
    mm = m.dropna()
    ref = mm[mm.index <= ref_month].iloc[-1] if ref_month is not None else mm.iloc[-1]
    return aum_ref * m / ref


def cost_coefficients(spread, sigma, adv, cstat, aum, Y: float = 0.5, default_spread: float = 0.005):
    """c_lin = c_stat + s/2 and k = Y sigma sqrt(AUM/ADV), with conservative fill-ins for gaps."""
    s = np.where(np.isfinite(spread), spread, default_spread)
    c_lin = cstat + 0.5 * s
    sig = np.where(np.isfinite(sigma), sigma, np.nanmedian(sigma) if np.isfinite(sigma).any() else 0.03)
    a = np.where(np.isfinite(adv) & (adv > 0), adv, np.nan)
    a = np.where(np.isfinite(a), a, np.nanmin(a) if np.isfinite(a).any() else 1e6)
    k = Y * sig * np.sqrt(aum / a)
    return c_lin, k


def trade_cost(d, c_lin, k):
    d = np.abs(np.asarray(d, float))
    return float(np.sum(c_lin * d + k * d ** 1.5))
