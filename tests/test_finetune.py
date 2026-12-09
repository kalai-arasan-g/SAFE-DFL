"""End-to-end DFL benchmark: decision-only loss, full-network training, backward compatibility."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from safedfl import finetune as ft  # noqa: E402
from test_step5 import _stage2, _synthetic  # noqa: E402

QUIET = dict(log=lambda *a: None)


def _prepared(**kw):
    P, bt, md, ms = _synthetic()
    s2 = _stage2(P, bt, md, ms, **kw, **QUIET)
    s2.roll_train(); s2.freeze_se(); s2.normalisers()
    return s2


def test_default_config_unchanged():
    s2 = _prepared()
    assert "lam_F" not in s2.cfg                     # old checkpoints stay valid


def test_decision_only_loss_is_minus_normalised_utility():
    s2 = _prepared(lam_F=0.0, lam_E=0.0, lam_S=0.0, trainable="all")
    assert s2.cfg["lam_F"] == 0.0
    tau = s2.starts[0]
    st = s2._start_state(tau)
    torch.manual_seed(1)
    r, _, _ = s2.forward_block(tau, st, train_mode=False)
    from safedfl.losses import utility
    expect = float(-utility(r, s2.gamma) / s2.norm["D"])
    s2.model.eval()                                 # no dropout, so the step sees the same forecasts
    s2.model.train = lambda mode=True: s2.model  # keep eval mode inside step
    rec = s2.step(tau)
    assert abs(rec["loss"] - expect) < 1e-8
    assert "gnorm_F" not in rec and rec["w_F"] == 1.0   # fit term not used, its weight never updated


def test_full_network_is_trained():
    s2 = _prepared(lam_F=0.0, lam_E=0.0, lam_S=0.0, trainable="all")
    before = [q.detach().clone() for q in s2.model.members[0].body.parameters()]
    s2.step(s2.starts[0])
    after = list(s2.model.members[0].body.parameters())
    assert any(not torch.allclose(a, b) for a, b in zip(after, before))


def test_regularised_variant_uses_fit_term():
    s2 = _prepared(lam_F=1.0, lam_E=0.0, lam_S=0.0, trainable="all")
    rec = s2.step(s2.starts[0])
    assert "gnorm_F" in rec and "gnorm_E" not in rec


def test_jobs_cover_variants_and_years():
    class C:  # minimal context
        cfg = {"refit_years": [2007, 2010]}
    jobs = ft.safedfl_jobs(C)
    assert len(jobs) == 2 * len(ft.SAFEDFL_VARIANTS) and set(v for v, _ in jobs) == set(ft.SAFEDFL_VARIANTS)
    assert ft.SAFEDFL_VARIANTS["d_e2e"]["lam_F"] == 0.0 and ft.SAFEDFL_SETTINGS["trainable"] == "all"


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print(k, "ok")


def test_safedfl_steps_end_to_end(tmp_path, monkeypatch):
    """Both variants on one synthetic refit, then the evaluation step with its zip."""
    import functools
    import json
    import pickle
    import zipfile
    from types import SimpleNamespace
    import pandas as pd
    from safedfl import data, pipeline, testports, train
    from safedfl.predictor import MLP, Ensemble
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
    from safedfl.train import mu_dict
    pickle.dump({str(t): v for t, v in mu_dict(ens, md, ms[30:39]).items()}, open(cdir / "mu_stage1.pkl", "wb"))
    (cdir / "common.json").write_text(json.dumps(dict(gamma=5.0, kappa=4, n_in=3, Lb=3, two_stage_val_utility_tuned=0.001,
                                                      stage1_val_rnc=0.05)))
    monkeypatch.setattr(data, "build_month_data", lambda *a: (md, {}))
    monkeypatch.setattr(data, "feature_columns", lambda p: ([], []))
    monkeypatch.setattr(pipeline, "_refit_inputs", lambda ctx, y: ({}, design, None, P, bt, tp))
    monkeypatch.setattr(ft, "require_frozen", lambda *a: {})
    monkeypatch.setattr(train, "Stage2", functools.partial(train.Stage2, Le=12, Ls=12))
    ctx = SimpleNamespace(res=res, frozen_path=None, dev_panel=None, macro=tmp_path,
                          b_prior=lambda: (0.005, float("inf")),
                          cfg=dict(refit_years=[2007], stage1=dict(seeds=[0, 1]), time_budget_min=100,
                                   stage2=dict(lr=3e-4, alpha=0.0, starts_per_epoch=2, smooth=1, max_epochs=2, patience=2),
                                   bootstrap=dict(draws=50, mean_block=3)))
    assert ft.safedfl_unfinished(ctx) == [0, 1]
    for task in (0, 1):
        assert ft.step_robust_safedfl(ctx, task) == 0
    for v in ft.SAFEDFL_VARIANTS:
        out = ft.safedfl_dir(ctx, v, 2007)
        s = json.loads((out / "summary.json").read_text())
        assert s["settings"]["trainable"] == "all" and s["scale_start"] == 4.0 and np.isfinite(s["validation"]["utility"])
        mu = pickle.load(open(out / "mu.pkl", "rb"))
        assert set(mu) == {str(t) for t in ms[30:39]} and not (out / "checkpoint.pt").exists()
    assert ft.safedfl_unfinished(ctx) == []
    assert ft.step_robust_safedfl(ctx, 0) == 0                 # finished: returns at once

    # evaluation
    warm, test = ms[30:34], ms[34:39]
    owner = {t: 2007 for t in warm + test}
    gam = {t: 5.0 for t in warm + test}
    monkeypatch.setattr(ft, "setup", lambda ctx, bt: ([2007], {2007: design}, {2007: {}}, warm, test, owner, gam))
    monkeypatch.setattr(pipeline, "load_inputs", lambda ctx, kind: (None, P, bt, tp))
    ev = res / "evaluation"
    ev.mkdir(parents=True)
    from safedfl.robust import run_path
    main = {}
    base = pickle.load(open(cdir / "mu_stage1.pkl", "rb"))
    for n, k in (("s_pto", 4), ("pto", 1), ("ei_dfl", 5), ("dfl_no_pricing", 6)):
        mu = {2007: {key: v.mean() + k * (v - v.mean()) for key, v in base.items()}}
        p = run_path(bt, mu, owner, gam, warm, test)
        p.to_csv(ev / f"path_{n}.csv")
        main[n] = p["r_net"]
    R = pd.DataFrame(main)
    R["market_ew"] = R["pto"] * 1.3
    R["market_tvw"] = R["pto"] * 1.2
    R.to_csv(ev / "monthly_net_excess_returns.csv")
    assert ft.step_safedfl_eval(ctx) == 0
    tab = pd.read_csv(res / "robustness" / "safe_dfl" / "safedfl_summary.csv").set_index("strategy")
    assert set(ft.SAFEDFL_VARIANTS) <= set(tab.index) and "vs_s_pto_sharpe_diff" in tab.columns
    assert np.isfinite(tab.loc["safe_dfl", "vs_ei_dfl_sharpe_diff"])
    z = zipfile.ZipFile(res / "safedfl_results.zip").namelist()
    assert "robustness/safe_dfl/safedfl_summary.csv" in z and "robustness/safe_dfl/safedfl_ic_summary.csv" in z


def test_safedfl_frictions_step(tmp_path, monkeypatch):
    """Friction scenarios for SAFE-DFL run on the synthetic market (two scenarios) and give the EW/TVW costs."""
    import json
    import pickle
    import zipfile
    from types import SimpleNamespace
    import pandas as pd
    from safedfl import pipeline, robust, testports
    P, bt, md, ms = _synthetic()
    tp, _, _ = testports.build(P, bt, ms)
    warm, test = ms[30:34], ms[34:39]
    owner = {t: 2007 for t in warm + test}
    gam = {t: 5.0 for t in warm + test}
    rng = np.random.default_rng(0)
    mu = {str(t): 0.01 * rng.normal(size=len(bt.sigmas[t][0])) for t in warm + test}
    res = tmp_path / "res"
    d = res / "robustness" / "safe_dfl" / "safe_dfl" / "2007"
    d.mkdir(parents=True)
    pickle.dump(mu, open(d / "mu.pkl", "wb"))
    (d / "summary.json").write_text("{}")
    d2 = res / "robustness" / "safe_dfl" / "d_e2e" / "2007"
    d2.mkdir(parents=True); (d2 / "summary.json").write_text("{}")
    monkeypatch.setattr(ft, "require_frozen", lambda *a: {})
    monkeypatch.setattr(ft, "setup", lambda ctx, bt: ([2007], {}, {2007: {"kappa": 4}}, warm, test, owner, gam))
    monkeypatch.setattr(pipeline, "load_inputs", lambda ctx, kind: (None, P, bt, tp))
    monkeypatch.setattr(robust, "load_mu", lambda c, m, n, k: {key: 2 * v for key, v in mu.items()})
    monkeypatch.setattr(robust, "SCENARIOS", {"base": {}, "costs_x2": {"cost_mult": 2.0}})
    ctx = SimpleNamespace(res=res, frozen_path=None, dev_panel=None, cfg=dict(refit_years=[2007], bootstrap=dict(draws=50, mean_block=3)))
    assert ft.step_safedfl_frictions(ctx) == 0
    s = pd.read_csv(res / "robustness" / "safedfl_frictions" / "summary.csv")
    assert set(s["scenario"]) == {"base", "costs_x2"} and "vs_safe_dfl_sharpe_diff" in s.columns
    b = pd.read_csv(res / "robustness" / "safedfl_frictions" / "benchmark_turnover_cost.csv", index_col=0)
    assert list(b.index) == ["ew", "tvw"] and (b["cost_bp_m"] >= 0).all()
    assert "robustness/safedfl_frictions/summary.csv" in zipfile.ZipFile(res / "safedfl_frictions_results.zip").namelist()


def test_safedfl_checks_steps(tmp_path, monkeypatch):
    """Ablation/sensitivity/seed checks of the proposed run: settings reach the trainer; evaluation and zip."""
    import functools
    import json
    import pickle
    import zipfile
    from types import SimpleNamespace
    import pandas as pd
    from safedfl import data, pipeline, testports, train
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
    (cdir / "common.json").write_text(json.dumps(dict(gamma=5.0, kappa=4, n_in=3, Lb=3, two_stage_val_utility_tuned=0.001,
                                                      stage1_val_rnc=0.05)))
    monkeypatch.setattr(data, "build_month_data", lambda *a: (md, {}))
    monkeypatch.setattr(data, "feature_columns", lambda p: ([], []))
    monkeypatch.setattr(pipeline, "_refit_inputs", lambda ctx, y: ({}, design, None, P, bt, tp))
    monkeypatch.setattr(ft, "require_frozen", lambda *a: {})
    seen = []
    real = train.Stage2
    def spy(*a, **k):
        seen.append(k)
        return real(*a, Le=12, Ls=12, **k)
    monkeypatch.setattr(train, "Stage2", spy)
    checks = {k: ft.SAFEDFL_CHECKS[k] for k in ("chk_start_kappa1", "chk_last_layer", "chk_fixed_wF", "chk_euler", "chk_seed1")}
    monkeypatch.setattr(ft, "SAFEDFL_CHECKS", checks)
    ctx = SimpleNamespace(res=res, frozen_path=None, dev_panel=None, macro=tmp_path,
                          b_prior=lambda: (0.005, float("inf")),
                          cfg=dict(refit_years=[2007], stage1=dict(seeds=[0, 1]), time_budget_min=100,
                                   stage2=dict(lr=3e-4, alpha=0.0, starts_per_epoch=2, smooth=1, max_epochs=1, patience=1),
                                   bootstrap=dict(draws=50, mean_block=3)))
    assert ft.check_jobs(ctx) == [(v, 2007) for v in checks]
    assert ft.step_robust_safedfl(ctx, 0) == 0                       # the main safe_dfl run
    for i in range(len(checks)):
        assert ft.step_robust_safedfl_checks(ctx, i) == 0
    k = {v: seen[i + 1] for i, v in enumerate(checks)}
    assert seen[0]["lr"] == 3e-4 and seen[0]["gradnorm"] and seen[0]["trainable"] == "all" and seen[0]["lam_E"] == 0
    assert k["chk_last_layer"]["trainable"] == "last" and not k["chk_fixed_wF"]["gradnorm"]
    assert k["chk_euler"]["lam_E"] == 0.3 and k["chk_seed1"]["seed"] == 1
    s = json.loads((ft.safedfl_dir(ctx, "chk_start_kappa1", 2007) / "summary.json").read_text())
    assert s["scale_start"] == 1.0
    warm, test = ms[30:34], ms[34:39]
    owner = {t: 2007 for t in warm + test}
    gam = {t: 5.0 for t in warm + test}
    monkeypatch.setattr(ft, "setup", lambda ctx, bt: ([2007], {2007: design}, {2007: {}}, warm, test, owner, gam))
    monkeypatch.setattr(pipeline, "load_inputs", lambda ctx, kind: (None, P, bt, tp))
    ev = res / "evaluation"
    ev.mkdir(parents=True)
    p = run_path(bt, {2007: {key: v.mean() + 4 * (v - v.mean()) for key, v in base.items()}}, owner, gam, warm, test)
    p.to_csv(ev / "path_s_pto.csv")
    pd.DataFrame({"s_pto": p["r_net"], "market_ew": p["r_net"] * 1.3}).to_csv(ev / "monthly_net_excess_returns.csv")
    assert ft.step_safedfl_checks_eval(ctx) == 0
    tab = pd.read_csv(res / "robustness" / "safedfl_checks" / "checks_summary.csv").set_index("strategy")
    assert set(checks) <= set(tab.index) and np.isfinite(tab.loc["chk_seed1", "vs_safe_dfl_sharpe_diff"])
    assert "robustness/safedfl_checks/checks_summary.csv" in zipfile.ZipFile(res / "safedfl_checks_results.zip").namelist()
