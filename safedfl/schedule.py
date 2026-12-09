"""Refit schedule and the test-data lock (methodology Sections 10.3 and 11).

Refits. At the end of December of each refit year Y the model is re-estimated on all data then
available: training targets up to December Y-2, validation targets January Y-1 to December Y
(early stopping and per-refit settings), and the model is then used for the next 36 formation
months (December Y to November Y+3, i.e. target months January Y+1 to December Y+3). The last
target month is December 2025; 2026 is a holdout that the pipeline never reads.

Lock. Hyperparameters are chosen on the development data (targets to December 2007) only. The
choice is written to frozen_config.json together with a hash of the development panel; every step
that reads the full panel refuses to run unless that file exists and is intact.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import pandas as pd


def refit_design(base: dict, year: int, last_target: str) -> dict:
    last_form = pd.Period(last_target, "M") - 1
    test_first = pd.Period(f"{year}-12", "M")
    test_last = min(test_first + 35, last_form)
    return dict(panel_start=base["panel_start"], train_end=f"{year - 2}-12", valid_end=f"{year}-12",
                test_first=str(test_first), test_last=str(test_last), year=year)


def test_months(d: dict):
    return list(pd.period_range(d["test_first"], d["test_last"], freq="M"))


def check_schedule(base: dict, years, last_target: str) -> pd.DataFrame:
    """Refit table; the test windows must tile the test period without gaps or overlaps."""
    rows = [refit_design(base, y, last_target) for y in years]
    for a, b in zip(rows[:-1], rows[1:]):
        if pd.Period(a["test_last"], "M") + 1 != pd.Period(b["test_first"], "M"):
            raise ValueError(f"refit windows do not tile: {a['test_last']} then {b['test_first']}")
    if pd.Period(rows[0]["test_first"], "M") != pd.Period(base["valid_end"], "M"):
        raise ValueError("the first test formation month must follow the development period")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------- lock
def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_frozen(path: Path, record: dict, dev_panel: Path):
    record = dict(record, dev_panel_sha256=file_hash(dev_panel), frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    body = json.dumps(record, indent=1, sort_keys=True, default=str)
    record["record_sha256"] = hashlib.sha256(body.encode()).hexdigest()
    Path(path).write_text(json.dumps(record, indent=1, sort_keys=True, default=str))
    return record


def require_frozen(path: Path, dev_panel: Path) -> dict:
    if not Path(path).exists():
        raise PermissionError("frozen_config.json not found: the test data stay locked until tuning is "
                              "finished and 'select' has frozen the configuration.")
    rec = json.loads(Path(path).read_text())
    stored = rec.pop("record_sha256", None)
    body = json.dumps(rec, indent=1, sort_keys=True, default=str)
    if stored != hashlib.sha256(body.encode()).hexdigest():
        raise PermissionError("frozen_config.json has been edited after freezing.")
    if rec["dev_panel_sha256"] != file_hash(dev_panel):
        raise PermissionError("the development panel changed after freezing.")
    return rec


def load_full_panel(path: Path, last_target: str) -> pd.DataFrame:
    """Full panel up to the last formation month whose target is <= last_target (2026 never read)."""
    p = pd.read_parquet(path)
    p["month"] = pd.PeriodIndex(p["month"].astype(str), freq="M")
    return p[p["month"] <= pd.Period(last_target, "M") - 1].reset_index(drop=True)
