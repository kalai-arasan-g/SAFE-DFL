# Data

No data files are included in this repository. All data are free and public, but the exchange files may not be
redistributed, so they must be downloaded again with the notebooks in `notebooks/` (about one day in total,
most of it the NSE download at one request per second).

## Sources

| Source | Used for |
|---|---|
| NSE daily bhavcopy (cash market), 1997–2025 | prices, previous close, high, low, traded value, number of trades |
| NSE corporate-action service, 1997–2026 | dividends, splits, bonuses, rights, schemes |
| NSE reference files `EQUITY_L.csv`, `symbolchange.csv` | exits (delistings, mergers) and symbol changes |
| NSE index constituent lists (Nifty 500, Microcap 250, Total Market); optional BSE list | sector labels |
| FRED (no key): DEXINUS, DCOILBRENTEU, INDIRLTLT01STM, INTGSBINM193N, INDIR3TIB01STM, IRSTCI01INM156N | macro states and short rate |
| IIMA Indian Fama–French–Momentum data library | risk-free rate and the four Indian factors |

## Folder layout after the data build

```
data/
├── raw/
│   ├── bhavcopy/YYYY/*.csv.zip        notebook 01
│   ├── corporate_actions/ca_YYYY.json notebook 02
│   ├── reference/                     notebooks 02 and 04 (EQUITY_L.csv, symbolchange.csv, index lists;
│   │                                  optional cost_schedule.csv to override the built-in cost schedule)
│   └── macro/                         notebook 04 (FRED series, iima_ff4_monthly.csv)
├── interim/                           caches
├── manual/                            optional manual overrides (for example delisting_overrides.csv)
└── processed/                         inputs of the model pipeline (below)
```

## Files the model pipeline needs (`python run.py check` tests that they are present)

| File | Built by |
|---|---|
| `data/processed/daily_returns.parquet` | notebook 03 |
| `data/processed/monthly_panel.parquet`, `universe.parquet` (used to build the panels) | notebook 03 |
| `data/processed/model_panel_FULL_LOCKED.parquet` (1999-01 to 2025-12) | notebook 04 |
| `data/processed/model_panel_dev.parquet` (to 2007-12 only) | notebook 04 |
| `data/processed/macro_monthly.parquet` | notebook 04 |
| `data/processed/design.json` (sample dates and fund-size reference) | notebooks 04 and 05 |
| `data/processed/cost_inputs_dev.parquet`, `risk_dev.pkl` | notebook 05 |
| `data/processed/phase2_check/aum_by_month.csv` | notebook 05 |
| `data/raw/macro/iima_ff4_monthly.csv` | notebook 04 |

The model panel has one row per stock and month: identifiers (`sid` = ISIN, `month`, `symbol`, `in_P`,
`tv_3m`), sectors (`sector`, `sector_source`, `cap_group`), the characteristics (`raw_*` and the ranked `x_*`),
missing-value flags (`m_*`), the macro states (`z_*`) and the target (`ret_next`, `rf_next`, `exret_next`).
All values for month t use only data available at the end of month t.
