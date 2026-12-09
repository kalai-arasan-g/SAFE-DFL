"""Tests for Phase 3: loss terms, test portfolios, end-to-end gradients through the portfolio path
(including the turnover reference), Stage 1, Stage 2 with checkpoint and resume, burn-in test."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from safedfl import testports  # noqa: E402
from safedfl.backtest import Backtest  # noqa: E402
from safedfl.data import MonthData  # noqa: E402
from safedfl.losses import euler, frozen_se, nw_se_mean, rnc, sharpe_cap, utility  # noqa: E402
from safedfl.predictor import MLP, Ensemble  # noqa: E402
from safedfl.train import Stage2, burnin_test, stage1  # noqa: E402


def test_losses():
    y = torch.randn(300, dtype=torch.float64)
    assert float(rnc(y * 2 + 1, y)) > 0.95 and float(rnc(-y, y)) < -0.95
    x = np.random.default_rng(0).normal(size=(400, 2))
    assert np.allclose(nw_se_mean(x, lags=0), x.std(0) / np.sqrt(400), rtol=1e-6)
    r = torch.tensor(np.random.default_rng(1).normal(0.01, 0.05, 48))
    # SDF prices the portfolio itself exactly when estimation and scoring windows coincide
    R = r.numpy()[:, None]
    le, b, mM, neg, e = euler(r, r, R, np.ones(1), prior=None)
    assert abs(e[0]) < 1e-12 and mM > 0
    # shrinkage toward a positive prior keeps b positive for a mildly losing window
    mild = r - r.mean() - 0.002
    assert euler(mild, mild, R, np.ones(1), floor=False, prior=None)[1] < 0
    assert euler(mild, mild, R, np.ones(1), floor=False)[1] > 0
    assert float(sharpe_cap(torch.tensor([0.01, 0.011, 0.012]), 1.0)) > 0
    neg = -r                                         # losing portfolio: b would be negative
    le2, b2, mM2, _, e2 = euler(neg, neg, R, np.ones(1), prior=None)
    assert b2 == 0.0 and abs(mM2 - 1) < 1e-12 and abs(e2[0] - float(r.mean())) < 1e-12
    _, b3, _, _, _ = euler(neg, neg, R, np.ones(1), floor=False, prior=None)
    assert b3 < 0
    assert abs(float(utility(r, 2.0)) - (r.mean() - r.var(unbiased=False)).item()) < 1e-12
    assert np.all(frozen_se(r.numpy()[:24], r.numpy()[24:], np.c_[R[24:], R[24:] * 2]) > 0)


def _synthetic(n=30, months=40, seed=5):
    rng = np.random.default_rng(seed)
    ms = pd.period_range("2010-01", periods=months, freq="M")
    rows, sig, cst, md = [], {}, [], {}
    f = rng.normal(size=(months, 3))
    for j, t in enumerate(ms):
        sids = [f"S{i:02d}" for i in sorted(rng.choice(n + 6, n, replace=False))]
        X = rng.normal(size=(n, 3)).astype(np.float32)
        ret = 0.01 + 0.02 * (X @ f[j]) / 3 + rng.normal(0, 0.06, n)
        for i, s in enumerate(sids):
            rows.append(dict(sid=s, month=t, ret_next=ret[i], rf_next=0.005, tv_3m=1e7 * (1 + i),
                             cap_group=("g" + s[-1]) if int(s[1:]) % 4 else "U:" + s,
                             raw_mom12=X[i, 0], raw_hi52=X[i, 1], raw_tvol=X[i, 2], raw_beta=-X[i, 0],
                             raw_rev=X[i, 1], raw_amihud=-X[i, 2]))
            cst.append(dict(sid=s, month=t, spread=0.004, sigma=0.02, adv=5e8))
        sig[t] = (sids, np.diag(np.full(n, 0.004)) + 0.0015)
        md[t] = MonthData(sids, X, ret - 0.005, np.arange(n), sids)
    P = pd.DataFrame(rows)
    P["exret_next"] = P["ret_next"] - P["rf_next"]
    costs = pd.DataFrame(cst).drop_duplicates(["sid", "month"])
    bt = Backtest(P, sig, costs, pd.Series(0.0015, index=ms), pd.Series(1e9, index=ms), sbar=0.30)
    return P, bt, md, list(ms)


def test_test_portfolios():
    P, bt, md, ms = _synthetic()
    net, gross, turn = testports.build(P, bt, ms)
    assert list(net.columns) == testports.NAMES and len(net) == len(ms)
    assert (net.values <= gross.values + 1e-12).all() and turn["ew"].iloc[0] > 0.99
    tw = testports.target_weights(P[P["month"] == ms[0]])
    assert all(abs(v.sum() - 1) < 1e-12 for v in tw.values()) and len(tw["mom12"]) == 6


def _stage2(P, bt, md, ms, **kw):
    torch.manual_seed(0)
    model = Ensemble([MLP(3) for _ in range(2)])
    for m in model.members:                      # give the forecasts a usable scale
        torch.nn.init.normal_(m.out.weight, std=0.02)
    net, _, _ = testports.build(P, bt, ms)
    return Stage2(model, md, bt, ms[:30], ms[30:], net, gamma=5.0, Lb=kw.pop("Lb", 3), Le=12, Ls=12, **kw)


def test_end_to_end_gradient_matches_finite_differences():
    """d(block utility)/d(theta) through forecasts, layer, turnover reference and costs."""
    P, bt, md, ms = _synthetic()
    s2 = _stage2(P, bt, md, ms)
    s2.roll_train()
    tau = s2.starts[2]
    st = s2._start_state(tau)
    s2.model.eval()

    def obj():
        r, _, _ = s2.forward_block(tau, st, train_mode=False)
        return -utility(r, 5.0)

    params = [p for p in s2.model.parameters() if p.requires_grad]
    loss = obj()
    grads = torch.autograd.grad(loss, params)
    rng = np.random.default_rng(0)
    errs = []
    for _ in range(3):
        dirs = [torch.as_tensor(rng.normal(size=p.shape), dtype=p.dtype) for p in params]
        an = float(sum((g * d).sum() for g, d in zip(grads, dirs)))
        h = 1e-5      # larger steps cross active-set changes; smaller ones hit float32 noise in the network
        with torch.no_grad():
            for p, d in zip(params, dirs): p.add_(h * d)
            lp = float(obj())
            for p, d in zip(params, dirs): p.sub_(2 * h * d)
            lm = float(obj())
            for p, d in zip(params, dirs): p.add_(h * d)
        fd = (lp - lm) / (2 * h)
        errs.append(abs(an - fd) / max(abs(fd), 1e-10))
    assert np.median(errs) < 0.02, errs


def test_stage1_and_stage2_with_resume():
    P, bt, md, ms = _synthetic()
    model, hist = stage1(md, ms[:30], ms[30:39], 3, seeds=(0, 1), max_epochs=5, patience=3, log=lambda *a: None)
    assert len(model.members) == 2 and len(hist) > 0
    net, _, _ = testports.build(P, bt, ms)
    with tempfile.TemporaryDirectory() as tdir:
        ck = Path(tdir) / "ck.pt"
        s2 = Stage2(model, md, bt, ms[:30], ms[30:39], net, gamma=5.0, Lb=3, Le=12, Ls=12, log=lambda *a: None)
        s2.fit(max_epochs=1, ckpt=ck)
        assert s2.epoch == 1 and len(s2.steps) == len(s2.starts) and ck.exists()
        assert {"F", "D", "E", "S", "b", "b_raw", "mean_M", "w_E", "forecast_sd"} <= set(s2.steps[0])
        assert s2.gn["D"] == 1.0 and 0.1 <= s2.gn["F"] <= 10 and "val_rnc" in s2.epochs[1]
        model2 = Ensemble([MLP(3) for _ in range(2)])
        s3 = Stage2(model2, md, bt, ms[:30], ms[30:39], net, gamma=5.0, Lb=3, Le=12, Ls=12, log=lambda *a: None)
        s3.fit(max_epochs=2, ckpt=ck)
        assert s3.epoch == 2 and len(s3.epochs) == 3
    choice, med, turn, tab = burnin_test(model, md, bt, ms[:30], 5.0, Lbs=(2, 4), n_blocks=5)
    assert set(med.index) == {2, 4} and (tab["distance"] >= 0).all()


def test_burnin_fallback_when_too_few_blocks():
    P, bt, md, ms = _synthetic()
    s2 = _stage2(P, bt, md, ms, Lb=24, log=lambda *a: None)      # 30 months: a 24-month burn-in leaves no block
    assert s2.Lb == "full" and s2.Lb_switched and len(s2.starts) > 0 and s2.cfg["Lb"] == "full"


if __name__ == "__main__":
    test_losses()
    test_test_portfolios()
    test_end_to_end_gradient_matches_finite_differences()
    test_stage1_and_stage2_with_resume()
    test_burnin_fallback_when_too_few_blocks()
    print("all step 5 tests passed")
