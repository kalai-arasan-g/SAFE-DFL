"""Characteristics, sectors, macro states and the model-ready monthly panel (methodology 3.4-3.6).

Every value for month t uses only data available at the end of month t:
  * daily-based characteristics use daily returns up to the last trading day of month t;
  * monthly macro series published with a lag (yields) enter with a one-month lag;
  * daily macro series (INR/USD, Brent) and market volatility use data up to month-end t;
  * ranks are taken within the month-t training universe.
The target is the return over month t+1 (including any exit return).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# characteristic name -> group (used for leave-one-group-out, methodology Section 8.3)
CHARACTERISTICS = {
    "rev": "momentum", "mom6": "momentum", "mom12": "momentum", "hi52": "momentum", "ind_mom": "momentum",
    "beta": "risk", "tvol": "risk", "ivol": "risk", "maxret": "risk", "skew": "risk",
    "tv": "liquidity", "amihud": "liquidity", "zero_days": "liquidity", "trade_size": "liquidity",
    "tv_trend": "liquidity",
}
MAIN_EXCLUDE = {"trade_size"}          # trade counts exist only from mid-2011: robustness only


# ----------------------------------------------------------------------------- sectors
NO_SECTOR = "Unclassified"


def static_sectors(sid_symbols: pd.DataFrame, industry: pd.DataFrame, bse: pd.DataFrame | None = None,
                   min_count: int = 10) -> pd.DataFrame:
    """sid -> sector and its source ('nse', 'bse' or 'none').

    NSE labels are matched by ISIN (the sid) first, then by any symbol the security used.
    Securities NSE cannot label are matched by ISIN in the optional BSE list, whose industries
    must already be mapped to NSE names (see sources.map_bse_industries).
    Industries with fewer than min_count labelled securities are pooled as 'Other'."""
    def lookup(frame):
        f = frame.dropna(subset=["industry"])
        isin = dict(zip(f["isin"].dropna(), f.loc[f["isin"].notna(), "industry"]))
        sym = dict(zip(f["symbol"].dropna(), f.loc[f["symbol"].notna(), "industry"])) if "symbol" in f else {}
        return isin, sym
    nse_isin, nse_sym = lookup(industry)
    bse_isin = lookup(bse)[0] if bse is not None and len(bse) else {}
    rows = []
    for sid, grp in sid_symbols.groupby("sid")["symbol"]:
        sec, src = nse_isin.get(sid), "nse"
        if sec is None:
            sec = next((nse_sym[x] for x in reversed(list(grp)) if x in nse_sym), None)
        if sec is None:
            sec, src = bse_isin.get(sid), "bse"
        if sec is None:
            sec, src = NO_SECTOR, "none"
        rows.append((sid, sec, src))
    out = pd.DataFrame(rows, columns=["sid", "sector", "sector_source"]).set_index("sid")
    counts = out.loc[out["sector"] != NO_SECTOR, "sector"].value_counts()
    small = set(counts[counts < min_count].index)
    out.loc[out["sector"].isin(small), "sector"] = "Other"
    return out


def assign_sectors(sid_symbols: pd.DataFrame, industry: pd.DataFrame, min_count: int = 10) -> pd.Series:
    """NSE-only labels as a Series (kept for compatibility)."""
    return static_sectors(sid_symbols, industry, None, min_count)["sector"]


def impute_sectors(daily: pd.DataFrame, U: pd.DataFrame, mkt: pd.Series, static: pd.DataFrame,
                   window: int = 252, min_obs: int = 120, min_members: int = 5,
                   min_corr: float = 0.10, beta_adjust: bool = False) -> pd.DataFrame:
    """Point-in-time sector for every universe stock-month (methodology 3.4, sector gaps).

    For each month t, a stock without a label is assigned to the sector whose average
    market-adjusted daily return over the trailing `window` trading days (ending on the last
    trading day of t) its own market-adjusted returns correlate with most. Sector averages use
    labelled universe stocks of month t with at least min_obs returns; 'Other' is not a candidate.
    A stock with fewer than min_obs returns, or whose best correlation is below min_corr, stays
    Unclassified. Only data up to the end of month t are used. With beta_adjust, returns are
    adjusted by each stock's own trailing beta instead of a beta of one.

    Returns sid, month, sector, sector_source ('nse', 'bse', 'imputed', 'none'),
    sector_imputed (0/1), impute_corr and impute_margin (best correlation, and its excess over
    the second best, for every stock that had enough history; NaN otherwise) and cap_group (the group a sector cap applies to: the sector,
    or the stock itself if it is still Unclassified)."""
    base = U[["sid", "month"]].copy()
    base = base.join(static[["sector", "sector_source"]], on="sid")
    base["sector"] = base["sector"].fillna(NO_SECTOR)
    base["sector_source"] = base["sector_source"].fillna("none")
    need = base["sector"] == NO_SECTOR
    if need.any():
        d = daily[daily["sid"].isin(set(U["sid"]))]
        R = d.pivot_table(index="date", columns="sid", values="ret", aggfunc="first").sort_index()
        E = R.sub(mkt.reindex(R.index), axis=0)
        pos = pd.Series(np.arange(len(E)), index=E.index)
        ends = pos.groupby(E.index.to_period("M")).max()
        cand_mask = (base["sector"] != NO_SECTOR) & (base["sector"] != "Other")
        assigned, conf = {}, {}
        for month, grp in base.groupby("month"):
            if month not in ends.index or not need.loc[grp.index].any():
                continue
            hi = ends[month] + 1
            W = E.iloc[max(0, hi - window):hi]
            if beta_adjust:
                Rw = R.iloc[max(0, hi - window):hi]
                mv = mkt.reindex(Rw.index).values[:, None]
                X = Rw.values
                ok_ = ~np.isnan(X) & ~np.isnan(mv)
                n_ = ok_.sum(0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    mx = np.where(ok_, X, 0).sum(0) / n_
                    mm = np.where(ok_, mv, 0).sum(0) / n_
                    cov = np.where(ok_, (X - mx) * (mv - mm), 0).sum(0) / (n_ - 1)
                    var = np.where(ok_, (mv - mm) ** 2, 0).sum(0) / (n_ - 1)
                    b = np.where(n_ > 2, cov / var, 1.0)
                b = np.where(np.isfinite(b), b, 1.0)
                W = pd.DataFrame(X - np.nan_to_num(mv) * b, index=Rw.index, columns=Rw.columns).where(Rw.notna())
            ok = W.notna().sum() >= min_obs
            lab = grp[cand_mask.loc[grp.index]]
            lab = lab[lab["sid"].isin(ok[ok].index)]
            sizes = lab["sector"].value_counts()
            lab = lab[lab["sector"].isin(sizes[sizes >= min_members].index)]
            tgt = grp.loc[need.loc[grp.index], "sid"]
            tgt = tgt[tgt.isin(ok[ok].index)]
            if lab.empty or tgt.empty:
                continue
            Y = pd.DataFrame({s: W[g["sid"]].mean(axis=1) for s, g in lab.groupby("sector")})
            Y = Y - Y.mean()
            X = W[tgt.values]
            M = X.notna().astype(float).values
            X0 = (X - X.mean()).fillna(0.0).values
            Yv = Y.fillna(0.0).values
            num = X0.T @ Yv
            den = np.sqrt((X0 ** 2).sum(0))[:, None] * np.sqrt(M.T @ (Yv ** 2))
            with np.errstate(invalid="ignore", divide="ignore"):
                C = np.where(den > 0, num / den, np.nan)
            Cs = np.where(np.isnan(C), -np.inf, C)
            order = np.argsort(-Cs, axis=1)
            best = order[:, 0]
            bestc = Cs[np.arange(len(best)), best]
            second = Cs[np.arange(len(best)), order[:, 1]] if Cs.shape[1] > 1 else np.full(len(best), -np.inf)
            for sid, j, c, c2 in zip(tgt.values, best, bestc, second):
                if np.isfinite(c):
                    conf[(sid, month)] = (c, c - c2 if np.isfinite(c2) else np.nan, Y.columns[j])
                    if c >= min_corr:
                        assigned[(sid, month)] = Y.columns[j]
        if assigned:
            key = pd.Series(assigned)
            idx = pd.MultiIndex.from_frame(base[["sid", "month"]])
            fill = key.reindex(idx).values
            hit = pd.notna(fill) & need.values
            base.loc[hit, "sector"] = fill[hit]
            base.loc[hit, "sector_source"] = "imputed"
        if conf:
            cf = pd.DataFrame.from_dict(conf, orient="index", columns=["impute_corr", "impute_margin", "impute_best"])
            cf.index = pd.MultiIndex.from_tuples(cf.index, names=["sid", "month"])
            base = base.join(cf, on=["sid", "month"])
    for c in ["impute_corr", "impute_margin"]:
        if c not in base:
            base[c] = np.nan
    if "impute_best" not in base:
        base["impute_best"] = pd.NA
    base["sector_imputed"] = (base["sector_source"] == "imputed").astype(np.int8)
    base = base.drop(columns="impute_best")
    base["cap_group"] = np.where(base["sector"] == NO_SECTOR, "U:" + base["sid"].astype(str), base["sector"])
    return base.reset_index(drop=True)


def validate_imputation(daily, U, mkt, static, share: float = 0.2, seed: int = 0,
                        start=None, end=None, **kw) -> pd.DataFrame:
    """Hide a random share of NSE-labelled stocks, impute them with no correlation cut-off, and
    return one row per hidden stock-month (in [start, end]) with the true sector, the best match,
    impute_corr, impute_margin and hit. Uses labels and past returns only, never future returns."""
    rng = np.random.default_rng(seed)
    lab = static.index[(static["sector_source"] == "nse") & (static["sector"] != "Other")]
    hide = rng.choice(np.asarray(lab), size=max(1, int(len(lab) * share)), replace=False)
    st2 = static.copy()
    st2.loc[hide, ["sector", "sector_source"]] = [NO_SECTOR, "none"]
    out = impute_sectors(daily, U, mkt, st2, min_corr=-1.0, **kw)
    out = out[out["sid"].isin(hide) & (out["sector_source"] == "imputed")].copy()
    if start is not None:
        out = out[out["month"] >= pd.Period(start, "M")]
    if end is not None:
        out = out[out["month"] <= pd.Period(end, "M")]
    out["true"] = out["sid"].map(static["sector"])
    out["hit"] = out["sector"] == out["true"]
    return out


def choose_corr_cutoff(val: pd.DataFrame, target: float = 0.6, grid=None, min_n: int = 200):
    """Smallest correlation cut-off whose retained assignments reach the target accuracy in the
    validation sample. Returns (cut-off or None, table of accuracy and retained share by cut-off)."""
    grid = np.round(np.arange(0.0, 0.61, 0.05), 2) if grid is None else grid
    rows = []
    for g in grid:
        k = val[val["impute_corr"] >= g]
        rows.append({"cutoff": g, "retained": len(k) / max(len(val), 1), "accuracy": k["hit"].mean() if len(k) else np.nan, "n": len(k)})
    tab = pd.DataFrame(rows)
    ok = tab[(tab["accuracy"] >= target) & (tab["n"] >= min_n)]
    return (float(ok["cutoff"].iloc[0]) if len(ok) else None), tab


# ----------------------------------------------------------------------------- market proxy
def market_returns(daily: pd.DataFrame, U: pd.DataFrame, top_n: int = 50) -> pd.DataFrame:
    """Daily traded-value-weighted return of the training universe, and of its top_n stocks.

    Weights are each stock's 3-month median traded value at the previous month-end, held fixed
    through the month, so the index uses only past information.
    """
    d = daily[["sid", "date", "ret"]].dropna().copy()
    d["form_month"] = d["date"].dt.to_period("M") - 1
    w = U[["sid", "month", "tv_3m", "rank"]].rename(columns={"month": "form_month"})
    m = d.merge(w, on=["sid", "form_month"])
    m["wr"] = m["tv_3m"] * m["ret"]
    allm = m.groupby("date").agg(wr=("wr", "sum"), w=("tv_3m", "sum"))
    top = m[m["rank"] <= top_n].groupby("date").agg(wr=("wr", "sum"), w=("tv_3m", "sum"))
    return pd.DataFrame({"mkt": allm["wr"] / allm["w"], "top": top["wr"] / top["w"]}).sort_index()


# ----------------------------------------------------------------------------- daily-based characteristics
def daily_characteristics(daily: pd.DataFrame, mkt: pd.Series, sids) -> pd.DataFrame:
    """beta, tvol, ivol, skew, hi52, maxret at each month-end, for the given securities."""
    d = daily[daily["sid"].isin(set(sids))]
    R = d.pivot_table(index="date", columns="sid", values="ret", aggfunc="first").sort_index()
    m = mkt.reindex(R.index)
    var252 = m.rolling(252, min_periods=150).var()
    beta = (R.rolling(252, min_periods=150).cov(m) + R.rolling(252, min_periods=150).cov(m.shift(1))).div(var252, axis=0)
    tvol = R.rolling(63, min_periods=40).std()
    var63 = m.rolling(63, min_periods=40).var()
    cov63 = R.rolling(63, min_periods=40).cov(m)
    ivol = np.sqrt((R.rolling(63, min_periods=40).var() - cov63.pow(2).div(var63, axis=0)).clip(lower=0))
    skew = R.rolling(252, min_periods=150).skew()
    idx = (1.0 + R.fillna(0.0)).cumprod()
    enough = R.notna().rolling(252, min_periods=1).sum() >= 150
    hi52 = (idx / idx.rolling(252, min_periods=150).max()).where(enough)
    month = R.index.to_period("M")
    ends = pd.Series(R.index, index=R.index).groupby(month).max()
    maxret = R.groupby(month).max()
    out = []
    for name, mat in [("beta", beta), ("tvol", tvol), ("ivol", ivol), ("skew", skew), ("hi52", hi52)]:
        s = mat.loc[ends.values].set_axis(ends.index).stack(future_stack=True).rename(name)
        out.append(s)
    out.append(maxret.stack(future_stack=True).rename("maxret"))
    res = pd.concat(out, axis=1)
    res.index.names = ["month", "sid"]
    return res.reset_index()


# ----------------------------------------------------------------------------- monthly characteristics
def monthly_characteristics(mp: pd.DataFrame, daily: pd.DataFrame, trading_days: pd.Series) -> pd.DataFrame:
    """rev, mom6, mom12, tv, tv_trend, zero_days, amihud, trade_size from the monthly panel
    (which includes months without trading) and daily traded values."""
    p = mp.sort_values(["sid", "month"]).copy()
    p["td"] = p["month"].map(trading_days).astype(float)
    p["lr"] = np.log1p(p["ret"])
    g = p.groupby("sid", sort=False)
    p["rev"] = p["ret"]
    p["mom6"] = np.expm1(g["lr"].transform(lambda x: x.shift(1).rolling(5, min_periods=4).sum()))
    p["mom12"] = np.expm1(g["lr"].transform(lambda x: x.shift(1).rolling(11, min_periods=8).sum()))
    med3 = g["med_traded_value"].transform(lambda x: x.rolling(3, min_periods=2).median())
    p["tv"] = np.log1p(med3)
    prior = g["med_traded_value"].transform(lambda x: x.shift(3).rolling(12, min_periods=6).median())
    p["tv_trend"] = np.log1p(med3) - np.log1p(prior)
    days3 = g["n_days"].transform(lambda x: x.rolling(3, min_periods=3).sum())
    td3 = g["td"].transform(lambda x: x.rolling(3, min_periods=3).sum())
    p["zero_days"] = 1.0 - days3 / td3
    # daily illiquidity and trade size, aggregated to months
    dd = daily[["sid", "date", "ret", "traded_value", "n_trades"]].copy()
    dd["month"] = dd["date"].dt.to_period("M")
    dd["illiq"] = np.where(dd["traded_value"] > 0, dd["ret"].abs() / dd["traded_value"] * 1e6, np.nan)
    dd["tsize"] = np.where(dd["n_trades"] > 0, dd["traded_value"] / dd["n_trades"], np.nan)
    agg = dd.groupby(["sid", "month"]).agg(il_sum=("illiq", "sum"), il_n=("illiq", "count"),
                                           ts_sum=("tsize", "sum"), ts_n=("tsize", "count")).reset_index()
    p = p.merge(agg, on=["sid", "month"], how="left")
    g = p.groupby("sid", sort=False)
    roll = lambda c: g[c].transform(lambda x: x.rolling(3, min_periods=1).sum())
    il_n3, ts_n3 = roll("il_n"), roll("ts_n")
    p["amihud"] = np.where(il_n3 >= 20, roll("il_sum") / il_n3, np.nan)
    p["trade_size"] = np.where(ts_n3 >= 20, np.log(roll("ts_sum") / ts_n3), np.nan)
    keep = ["sid", "month", "rev", "mom6", "mom12", "tv", "tv_trend", "zero_days", "amihud", "trade_size"]
    return p[keep]


# ----------------------------------------------------------------------------- macro
def macro_states(series: dict, mkt_top_daily: pd.Series, months: pd.PeriodIndex) -> pd.DataFrame:
    """z_t for each month t, and rf for each return month.

    series: dict with short_rate and gsec10 (percent per year; daily, monthly or Period-indexed),
    inr_usd and brent (daily), and optionally rf_monthly (Period-indexed monthly risk-free return,
    decimal, for the month it is earned, e.g. from the IIMA library). Yields are monthly averages
    known only after the month ends, so they enter the state with a one-month lag. Where
    rf_monthly is missing, rf for month m comes from the short rate of month m-1."""
    out = pd.DataFrame(index=months)
    to_m = lambda s: s if isinstance(s.index, pd.PeriodIndex) else s.groupby(s.index.to_period("M")).mean()
    short = to_m(series["short_rate"]).reindex(months).ffill(limit=3)
    g10 = to_m(series["gsec10"]).reindex(months).ffill(limit=3)
    out["z_short_rate"] = short.shift(1)
    out["z_term_spread"] = (g10 - short).shift(1)
    rv = mkt_top_daily.rolling(21, min_periods=15).std() * np.sqrt(252)
    out["z_log_rv"] = np.log(rv.groupby(rv.index.to_period("M")).last().where(lambda x: x > 0)).reindex(months)
    for key, name in [("inr_usd", "z_dlog_inr"), ("brent", "z_dlog_brent")]:
        s = series[key]
        last = s.groupby(s.index.to_period("M")).last().reindex(months).ffill(limit=1)
        out[name] = np.log(last).diff()
    rf_short = (1.0 + short.shift(1) / 100.0) ** (1.0 / 12.0) - 1.0
    rf_m = series.get("rf_monthly")
    out["rf"] = rf_m.reindex(months).combine_first(rf_short) if rf_m is not None else rf_short
    out.index.name = "month"
    return out


# ----------------------------------------------------------------------------- model panel
def rank_normalise(df: pd.DataFrame, cols, by: str = "month") -> pd.DataFrame:
    """Cross-sectional rank mapped to [-1, 1] within each month; missing stays missing."""
    out = pd.DataFrame(index=df.index)
    for c in cols:
        r = df.groupby(by)[c].rank(method="average")
        n = df.groupby(by)[c].transform("count")
        out[f"x_{c}"] = np.where(n > 1, 2.0 * (r - 1.0) / (n - 1.0) - 1.0, np.nan)
    return out


def build_model_panel(U, daily_chars, monthly_chars, sectors, macro, mp, missing_share: float = 0.05):
    base = U[["sid", "month", "symbol", "in_P", "tv_3m"]].copy()
    base = base.merge(monthly_chars, on=["sid", "month"], how="left")
    base = base.merge(daily_chars, on=["sid", "month"], how="left")
    if isinstance(sectors, pd.DataFrame) and "month" in sectors:
        cols = [c for c in ["sector", "sector_source", "sector_imputed", "cap_group"] if c in sectors]
        base = base.merge(sectors[["sid", "month"] + cols], on=["sid", "month"], how="left")
        base["sector"] = base["sector"].fillna(NO_SECTOR)
    else:
        base["sector"] = base["sid"].map(sectors).fillna(NO_SECTOR)
    if "cap_group" not in base:
        base["cap_group"] = np.where(base["sector"] == NO_SECTOR, "U:" + base["sid"].astype(str), base["sector"])
    else:
        base["cap_group"] = base["cap_group"].fillna("U:" + base["sid"].astype(str))
    # industry momentum: average 12-month momentum of the stock's sector; undefined if unclassified
    base["ind_mom"] = base.groupby(["month", "sector"])["mom12"].transform("mean")
    base.loc[base["sector"] == NO_SECTOR, "ind_mom"] = np.nan
    chars = list(CHARACTERISTICS)
    x = rank_normalise(base, chars)
    for c in chars:
        miss = x[f"x_{c}"].isna()
        if miss.mean() > missing_share:
            base[f"m_{c}"] = miss.astype(np.int8)
        x[f"x_{c}"] = x[f"x_{c}"].fillna(0.0)
    base = pd.concat([base.rename(columns={c: f"raw_{c}" for c in chars}), x], axis=1)
    tgt = mp[["sid", "month", "ret"]].copy()
    tgt["month"] = tgt["month"] - 1
    base = base.merge(tgt.rename(columns={"ret": "ret_next"}), on=["sid", "month"], how="left")
    rf_next = macro["rf"].copy()
    rf_next.index = rf_next.index - 1
    base["rf_next"] = base["month"].map(rf_next)
    base["exret_next"] = base["ret_next"] - base["rf_next"]
    zcols = [c for c in macro.columns if c.startswith("z_")]
    base = base.merge(macro[zcols].reset_index(), on="month", how="left")
    return base.sort_values(["month", "sid"]).reset_index(drop=True)
