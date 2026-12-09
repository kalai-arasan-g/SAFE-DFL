"""Ablation options of the calibration learner: frozen terms, myopic gradient, start scale, job list."""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from safedfl import robust, testports  # noqa: E402
from safedfl.ei_dfl import Calibrator, PathRoller, learn_theta  # noqa: E402
from test_v4 import GAMMA, _setup  # noqa: E402

QUIET = dict(log=lambda *a: None)


def _learn(**kw):
    P, bt, md, ms, mu, groups, feats = _setup()
    net, _, _ = testports.build(P, bt, ms)
    oos = {t: mu[t] for t in ms[:24]}
    args = dict(lam_E=0.3, ridge=0.1, iters=8, lr=0.1, burn=3, objective="student_t", nu=3.0)
    args.update(kw)
    return learn_theta(bt, oos, feats, groups, 4.0, GAMMA, net, **args, **QUIET), groups


def test_defaults_equal_the_proposed_method():
    (c1, h1), _ = _learn()
    (c2, h2), _ = _learn(freeze=(), myopic=False, start_kappa=None)
    assert np.allclose(h1["loss"], h2["loss"])
    for a, b in zip(c1.parameters(), c2.parameters()):
        assert torch.allclose(a, b)


def test_frozen_terms_stay_at_zero_and_others_move():
    (cal, hist), _ = _learn(freeze=("s_liq", "s_grp"))
    assert torch.all(cal.s_liq == 0) and torch.all(cal.s_grp == 0)
    assert abs(float(cal.s0) - np.log(4.0)) > 1e-4 or abs(float(cal.a)) > 1e-4
    (cal2, _), _ = _learn(freeze=("s_grp",))
    assert torch.all(cal2.s_grp == 0) and torch.any(cal2.s_liq != 0)
    (cal3, _), _ = _learn(freeze=("s_liq",))
    assert torch.all(cal3.s_liq == 0) and torch.any(cal3.s_grp[:-1] != 0)


def test_start_kappa_changes_start_and_ridge_centre():
    (cal, hist), _ = _learn(start_kappa=1.0, iters=0)
    assert abs(float(torch.exp(cal.s0)) - 1.0) < 1e-12
    assert abs(float(cal.start["s0"])) < 1e-12           # ridge is centred at log(1) = 0
    assert abs(hist["scale"].iloc[0] - 1.0) < 1e-12


def test_myopic_cuts_only_the_carry_gradient():
    P, bt, md, ms, mu, groups, feats = _setup()
    months = ms[:10]
    roller = PathRoller(bt, months, GAMMA)
    grads = {}
    for myopic in (False, True):
        cal = Calibrator(len(groups), 4.0)
        r = roller.run(lambda t: cal(torch.as_tensor(mu[t], dtype=torch.float64), *feats[t]), myopic=myopic)
        r.sum().backward()
        grads[myopic] = cal.s0.grad.clone()
        # the forward path itself is the same
        with torch.no_grad():
            cal0 = Calibrator(len(groups), 4.0)
            r0 = roller.run(lambda t: cal0(torch.as_tensor(mu[t], dtype=torch.float64), *feats[t]), myopic=not myopic)
        assert np.allclose(r.detach().numpy(), r0.numpy(), atol=1e-10)
    assert not torch.allclose(grads[False], grads[True])
    # with one month there is nothing to carry: both gradients agree
    roller1 = PathRoller(bt, months[:1], GAMMA)
    g = []
    for myopic in (False, True):
        cal = Calibrator(len(groups), 4.0)
        roller1.run(lambda t: cal(torch.as_tensor(mu[t], dtype=torch.float64), *feats[t]), myopic=myopic).sum().backward()
        g.append(cal.s0.grad.clone())
    assert torch.allclose(g[0], g[1])


def test_ablation_jobs_and_configs():
    ctx = SimpleNamespace(cfg=dict(meta=dict(nu=3.0, objective="student_t"), stage2=dict(b_prior=[0.005, "inf"]),
                                   refit_years=[2007, 2010, 2013]))
    jobs = robust.ablation_jobs(ctx)
    assert len(jobs) == len(robust.ABLATIONS) * 3 and len(set(jobs)) == len(jobs)
    c = robust.variant_ctx(ctx, "in_sample_forecasts", robust.ABLATIONS)
    assert c.cfg["meta"]["forecast_source"] == "in_sample" and "forecast_source" not in ctx.cfg["meta"]
    c = robust.variant_ctx(ctx, "scale_only", robust.ABLATIONS)
    assert c.cfg["meta"]["freeze"] == ["s_liq", "s_grp"] and c.cfg["meta"]["nu"] == 3.0
    c = robust.variant_ctx(ctx, "myopic_gradient", robust.ABLATIONS)
    assert c.cfg["meta"]["myopic"] is True
    # robustness variants still work unchanged
    assert robust.variant_ctx(ctx, "nu_5").cfg["meta"]["nu"] == 5.0
    with tempfile.TemporaryDirectory() as d:
        rob = Path(d) / "robustness"
        (rob / "ablations" / "no_ridge" / "2007" / "ei_dfl_seed0").mkdir(parents=True)
        (rob / "ablations" / "no_ridge" / "2007" / "ei_dfl_seed0" / "summary.json").write_text("{}")
        (rob / "ablations" / "no_ridge" / "2007" / "ei_dfl_seed0" / "mu.pkl").write_bytes(b"x")
        (rob / "ablation_summary.csv").write_text("a\n1\n")
        import zipfile
        names = zipfile.ZipFile(robust.zip_ablations(rob)).namelist()
        assert "robustness/ablation_summary.csv" in names
        assert "robustness/ablations/no_ridge/2007/ei_dfl_seed0/summary.json" in names
        assert not any(n.endswith("mu.pkl") for n in names)


def test_run_meta_in_sample_source_end_to_end():
    import copy
    import json
    import pickle
    from safedfl import pipeline
    from safedfl.ei_dfl import run_meta
    from test_v4 import _panel
    P, bt, md, ms, *_ = _setup()
    pan = _panel(P)
    net, _, _ = testports.build(P, bt, ms)
    cfg = dict(method="meta", gamma_rule="implied", kappa_grid=[1, 2], stage1=dict(seeds=[0], wd=1e-4, max_epochs=3, patience=2),
               burnin=dict(lengths=[3], full_max_months=120, cap=3),
               meta=dict(init_months=18, step_months=6, iters=2, lr=0.05, burn=2, ridge=0.1, objective="student_t", nu=3.0))
    design = dict(panel_start="2010-01", train_end="2012-07", valid_end="2013-04")
    with tempfile.TemporaryDirectory() as t:
        mk = lambda c: SimpleNamespace(cfg=c, b_prior=lambda: (0.005, float("inf")), macro=Path(t), res=Path(t))
        common = Path(t) / "common"
        pipeline.run_common(mk(cfg), design, pan, P, bt, net, common)
        conf = dict(lam_E=0.3, ridge=0.1)
        run_meta(mk(cfg), design, pan, bt, net, common, Path(t) / "wf", conf, 0, log=lambda *a: None)
        c2 = copy.deepcopy(cfg); c2["meta"]["forecast_source"] = "in_sample"
        run_meta(mk(c2), design, pan, bt, net, common, Path(t) / "is", conf, 0, log=lambda *a: None)
        s_wf = json.loads((Path(t) / "wf" / "summary.json").read_text())
        s_is = json.loads((Path(t) / "is" / "summary.json").read_text())
        assert s_wf["ablation"]["forecast_source"] == "walk_forward" and s_is["ablation"]["forecast_source"] == "in_sample"
        assert s_wf["n_oos_months"] == s_is["n_oos_months"] > 0          # same learning months, only the forecasts differ
        assert s_wf["theta"] != s_is["theta"]
        assert s_wf["ablation"]["freeze"] == [] and s_wf["ablation"]["myopic"] is False
        wf = pickle.load(open(common / "mu_walk_forward.pkl", "rb"))
        assert len(wf) == s_wf["n_oos_months"]
