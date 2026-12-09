"""Optional holdout lock: confirmation of the frozen EI-DFL benchmark on data after December 2025.

Step A, 'holdout-lock' (run now): the next scheduled refit, year 2025, is trained exactly as the
frozen configuration prescribes, on data up to December 2025 only (training targets to Dec 2023,
validation targets Jan 2024 - Dec 2025). Its trained models and the evaluation plan below are then
fingerprinted (sha256) in holdout_lock.json BEFORE any 2026 data are processed.

Step B, 'holdout-evaluate' (later, after the 2026 data are built): the locked models are applied,
unchanged, to the 2026 formation months and evaluated as the plan says.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from .schedule import file_hash, refit_design, require_frozen

HOLDOUT_YEAR = 2025
PLAN = {
    "purpose": "post-freeze confirmation of the frozen version-5 EI-DFL on data no version has seen",
    "models": "refit 2025 of the frozen configuration (ei_dfl = A_meta_E0.3, dfl_no_pricing = E_meta_E0), "
              "tuned two-stage, untuned two-stage, equal-weighted and traded-value-weighted benchmarks",
    "months": "target months January 2026 to the last complete month with data (expected November 2026); "
              "portfolios carried from the December 2025 holdings of the main test",
    "unchanged": "frozen configuration, trained models fingerprinted here, cost model, constraints, AUM rule, "
                 "risk model specification; nothing is re-estimated on 2026 returns",
    "report": "monthly net excess returns, cumulative return, mean, volatility, Sharpe, CE utility, max drawdown, "
              "turnover, cost; differences EI-DFL minus each comparator",
    "primary_check": "EI-DFL's holdout CE utility is at least the tuned two-stage's and above equal-weighted's",
    "inference": "descriptive only: about 11 months cannot establish significance; the holdout is reported "
                 "as a consistency check next to the 2008-2025 test, whatever its result",
}


def _sha_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def step_holdout_lock(ctx):
    from .pipeline import load_inputs, log, run_common, run_stage2      # local import (pipeline imports this module)
    rec = require_frozen(ctx.frozen_path, ctx.dev_panel)
    if not (ctx.res / "evaluation" / "performance_full_period.csv").exists():
        log("the main 2008-2025 evaluation is not finished: run the main pipeline first")
        return 2
    hd = ctx.res / "holdout2026"
    lock = hd / "holdout_lock.json"
    if lock.exists():
        log(f"already locked: {lock}")
        return 0
    design = refit_design(ctx.design, HOLDOUT_YEAR, ctx.cfg["last_target"])
    panel, panel_P, bt, tp = load_inputs(ctx, "full")          # formation months to Nov 2025: no 2026 returns
    out = hd / f"refit_{HOLDOUT_YEAR}"
    log(f"holdout refit {HOLDOUT_YEAR}: training targets to {design['train_end']}, validation to {design['valid_end']}")
    run_common(ctx, design, panel, panel_P, bt, tp, out / "common", forecast_months=())
    for model in ("ei_dfl", "dfl_no_pricing"):
        conf = {k: v for k, v in rec[model].items() if k != "name"}
        code = run_stage2(ctx, design, panel, bt, tp, out / "common", out / f"{model}_seed0", conf, 0, forecast_months=())
        if code:
            return code
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.suffix in (".pt", ".json", ".pkl", ".csv"))
    code_dir = Path(__file__).resolve().parent
    record = dict(
        locked_at=time.strftime("%Y-%m-%d %H:%M:%S"), version=rec.get("version"), refit_year=HOLDOUT_YEAR, design=design,
        frozen_config_sha256=file_hash(ctx.frozen_path), plan=PLAN,
        model_files={str(p.relative_to(hd)): file_hash(p) for p in files},
        code_files={p.name: file_hash(p) for p in sorted(code_dir.glob("*.py"))},
        note="Created before any 2026 data were processed. Step B must find every hash unchanged.")
    body = json.dumps(record, indent=1, sort_keys=True)
    record["record_sha256"] = _sha_text(body)
    lock.write_text(json.dumps(record, indent=1, sort_keys=True))
    log(f"LOCKED: {len(files)} model files fingerprinted in {lock} (record {record['record_sha256'][:12]})")
    return 0


def verify_lock(ctx) -> dict:
    """For step B: every fingerprint must still match."""
    hd = ctx.res / "holdout2026"
    rec = json.loads((hd / "holdout_lock.json").read_text())
    stored = rec.pop("record_sha256")
    if stored != _sha_text(json.dumps(rec, indent=1, sort_keys=True)):
        raise PermissionError("holdout_lock.json was edited after locking")
    if rec["frozen_config_sha256"] != file_hash(ctx.frozen_path):
        raise PermissionError("frozen_config.json changed after the holdout lock")
    for f, h in rec["model_files"].items():
        if file_hash(hd / f) != h:
            raise PermissionError(f"locked model file changed: {f}")
    return rec
