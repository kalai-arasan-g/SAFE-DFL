"""Download NSE bhavcopy files and build the daily and monthly tables.

Usage (run on your own machine; NSE archives must be reachable):
    python download_bhavcopy.py --start 2024-07-01 --end 2024-07-31     # small test first
    python download_bhavcopy.py --start 1997-01-01 --end 2025-12-31     # full history
"""
import argparse
import json
from datetime import date
from pathlib import Path

from safedfl_data.bhavcopy import BhavcopyConfig, build_daily_table, download_range
from safedfl_data.panel import daily_returns, monthly_panel

ap = argparse.ArgumentParser()
ap.add_argument("--start", required=True, type=date.fromisoformat)
ap.add_argument("--end", required=True, type=date.fromisoformat)
ap.add_argument("--data", default="data", type=Path)
ap.add_argument("--pause", default=1.0, type=float, help="seconds between requests")
args = ap.parse_args()

cfg = BhavcopyConfig(raw_dir=args.data / "raw" / "bhavcopy", pause_seconds=args.pause)
summary = download_range(args.start, args.end, cfg)
(args.data / "logs").mkdir(parents=True, exist_ok=True)
(args.data / "logs" / f"download_{args.start}_{args.end}.json").write_text(json.dumps(summary, indent=1))

daily = build_daily_table(cfg, out_path=args.data / "interim" / "daily_raw.parquet")
rets = daily_returns(daily)   # dividends are added once the corporate-action module is in place
rets.to_parquet(args.data / "interim" / "daily_returns.parquet", index=False)
monthly_panel(rets).to_parquet(args.data / "interim" / "monthly_panel.parquet", index=False)
print(f"{daily['date'].nunique()} trading days, {rets['sid'].nunique()} securities")
