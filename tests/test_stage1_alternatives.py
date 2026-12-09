"""Stage 1 model comparison: helpers and both steps on synthetic data."""
import json
import pickle
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from safedfl import stage1_alternatives as s1  # noqa: E402
from test_step5 import _synthetic  # noqa: E402


def test_helpers():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(2000, 3))
    Y = X @ np.array([0.5, -0.2, 0.0]) + 0.1 * rng.normal(size=2000)
    f = s1.fit_ridge(X, Y, 1e-6)
    assert np.corrcoef(f(X), Y)[0, 1] > 0.95
    g = s1.rank_gauss_np(np.array([3.0, 1.0, 2.0]))
    assert g[1] < g[2] < g[0] and abs(g.sum()) < 1e-12
    z = s1.zscore(np.array([1.0, 2.0, 3.0]))
    assert abs(z.mean()) < 1e-12 and abs(z.std() - 1) < 1e-12
    assert np.all(s1.zscore(np.ones(4)) == 0)
    assert s1.SCALES[0] == 0.0005 and abs(s1.SCALES[-1] - 0.128) < 1e-12


def test_steps_end_to_end(tmp_path, monkeypatch):
    from safedfl import data, pipeline, testports
    from safedfl.predictor import MLP, Ensemble
    from safedfl.robust import run_path
    from safedfl.train import mu_dict
    P, bt, md, ms = _synthetic()
    tp, _, _ = testports.build(P, bt, ms)
    design = dict(panel_start=str(ms[0]), train_end=str(ms[30]), valid_end=str(ms[34]),
                  test_first=str(ms[34]), test_last=str(ms[38]), year="2007")
    res = tmp_path / "res"
    cdir = res / "refits" / "2007" / "common"
    cdir.mkdir(parents=True)
    torch.manual_seed(0)
    ens = Ensemble([MLP(3) for _ in range(2)])
    for m in ens.members:
        torch.nn.init.normal_(m.out.weight, std=0.02)
    torch.save(ens.state_dict(), cdir / "stage1_ensemble.pt")
    base = {str(t): v for t, v in mu_dict(ens, md, ms[30:39]).items()}
    (cdir / "common.json").write_text(json.dumps(dict(gamma=5.0, kappa=4, n_in=3, two_stage_val_utility_tuned=0.001)))
    monkeypatch.setattr(data, "build_month_data", lambda *a: (md, {}))
    monkeypatch.setattr(data, "feature_columns", lambda p: (["x_mom12", "x_a", "m_b"], []))
    monkeypatch.setattr(pipeline, "_refit_inputs", lambda ctx, y: ({}, design, None, P, bt, tp))
    monkeypatch.setattr(s1, "require_frozen", lambda *a: {})
    monkeypatch.setattr(s1, "SCALES", [0.001, 0.004, 0.016])
    ctx = SimpleNamespace(res=res, frozen_path=None, dev_panel=None, macro=tmp_path,
                          cfg=dict(refit_years=[2007], stage1=dict(seeds=[0, 1]), bootstrap=dict(draws=50, mean_block=3)))
    assert s1.s1_unfinished(ctx) == [0]
    assert s1.step_robust_stage1(ctx, 0) == 0
    out = s1.s1_dir(ctx, 2007)
    ch = pd.read_csv(out / "choices.csv").set_index("model")
    assert set(ch.index) == set(s1.MODELS)
    for m in s1.MODELS:
        mu = pickle.load(open(out / m / "mu.pkl", "rb"))
        assert set(mu) == {str(t) for t in ms[30:39]}
        assert ch.loc[m, "scale"] in (0.001, 0.004, 0.016)
        t = str(ms[35]); z = s1.zscore(mu[t] - mu[t].mean())
        assert abs(mu[t].mean() - ch.loc[m, "level"]) < 1e-9 and abs(mu[t].std() - ch.loc[m, "scale"]) < 1e-9
    # mlp_zscore ranks stocks exactly as the network does
    t = str(ms[36])
    assert np.corrcoef(pickle.load(open(out / "mlp_zscore" / "mu.pkl", "rb"))[t], base[t])[0, 1] > 0.9999
    assert s1.step_robust_stage1(ctx, 0) == 0

    warm, test = ms[30:34], ms[34:39]
    owner = {t: 2007 for t in warm + test}
    gam = {t: 5.0 for t in warm + test}
    monkeypatch.setattr(s1, "setup", lambda ctx, bt: ([2007], {2007: design}, {2007: {}}, warm, test, owner, gam))
    monkeypatch.setattr(pipeline, "load_inputs", lambda ctx, kind: (None, P, bt, tp))
    ev = res / "evaluation"
    ev.mkdir(parents=True)
    main = {}
    for n, k in (("s_pto", 4), ("pto", 1), ("ei_dfl", 5)):
        p = run_path(bt, {2007: {key: v.mean() + k * (v - v.mean()) for key, v in base.items()}}, owner, gam, warm, test)
        p.to_csv(ev / f"path_{n}.csv"); main[n] = p["r_net"]
    R = pd.DataFrame(main)
    R["market_ew"] = R["pto"] * 1.3
    R["market_tvw"] = R["pto"] * 1.2
    R.to_csv(ev / "monthly_net_excess_returns.csv")
    assert s1.step_stage1_eval(ctx) == 0
    tab = pd.read_csv(res / "robustness" / "stage1_models" / "stage1_summary.csv").set_index("strategy")
    assert set(s1.MODELS) <= set(tab.index)
    names = zipfile.ZipFile(res / "stage1_results.zip").namelist()
    assert "robustness/stage1_models/stage1_summary.csv" in names and "robustness/stage1_models/stage1_ic_summary.csv" in names
