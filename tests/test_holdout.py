"""2026 holdout lock."""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from safedfl import holdout  # noqa: E402
from safedfl.schedule import file_hash, refit_design  # noqa: E402
from safedfl.schedule import test_months as _test_months  # noqa: E402


def test_refit_2025_uses_no_2026_data():
    d = refit_design(dict(panel_start="1999-01"), 2025, "2025-12")
    assert d["train_end"] == "2023-12" and d["valid_end"] == "2025-12"
    assert _test_months(d) == []          # nothing to forecast inside the locked data


def _fake(tmp):
    res = Path(tmp)
    hd = res / "holdout2026"
    (hd / "refit_2025" / "common").mkdir(parents=True)
    f = hd / "refit_2025" / "common" / "stage1_ensemble.pt"
    f.write_bytes(b"weights")
    fz = res / "frozen_config.json"
    fz.write_text("{}")
    rec = dict(frozen_config_sha256=file_hash(fz), model_files={"refit_2025/common/stage1_ensemble.pt": file_hash(f)})
    body = json.dumps(rec, indent=1, sort_keys=True)
    rec["record_sha256"] = holdout._sha_text(body)
    (hd / "holdout_lock.json").write_text(json.dumps(rec, indent=1, sort_keys=True))
    return SimpleNamespace(res=res, frozen_path=fz), f


def test_lock_detects_changes():
    with tempfile.TemporaryDirectory() as t:
        ctx, f = _fake(t)
        holdout.verify_lock(ctx)
        f.write_bytes(b"retrained")
        with pytest.raises(PermissionError, match="model file changed"):
            holdout.verify_lock(ctx)
    with tempfile.TemporaryDirectory() as t:
        ctx, f = _fake(t)
        lock = ctx.res / "holdout2026" / "holdout_lock.json"
        r = json.loads(lock.read_text()); r["frozen_config_sha256"] = "x"; lock.write_text(json.dumps(r))
        with pytest.raises(PermissionError, match="edited"):
            holdout.verify_lock(ctx)
