"""Return predictor (methodology Section 4.1): small feed-forward network shared across stocks,
three hidden layers of 32, 16 and 8 ReLU units with dropout 0.1, linear output in monthly
excess-return units. Several networks from different seeds are averaged."""
from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, n_in: int, hidden=(32, 16, 8), dropout: float = 0.1):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        self.body = nn.Sequential(*layers)
        self.out = nn.Linear(d, 1)
        nn.init.zeros_(self.out.bias)
        nn.init.normal_(self.out.weight, std=1e-3)

    def forward(self, x):
        return self.out(self.body(x)).squeeze(-1)


class Ensemble(nn.Module):
    """Average of member networks. In Stage 2 the ensemble is trained end to end as one model:
    the portfolio layer sees only the average forecast, so this costs no more layer solves than
    training a single network."""
    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)
        # forecast scale (v2): exp(log_scale) multiplies the cross-sectional spread of the averaged
        # forecast around its mean over the portfolio universe (exactly the two-stage scale kappa).
        # Fixed at 1 in Stage 1; in Stage 2 it starts at the validated kappa and is learned.
        self.log_scale = nn.Parameter(torch.zeros(()), requires_grad=False)

    def forward(self, x, center_idx=None):
        m = torch.stack([mm(x) for mm in self.members]).mean(0)
        if not self.log_scale.requires_grad and float(self.log_scale) == 0.0:
            return m
        c = (m[torch.as_tensor(center_idx)] if center_idx is not None else m).mean()
        return c + torch.exp(self.log_scale) * (m - c)

    def set_scale(self, kappa: float, learn: bool = True):
        with torch.no_grad():
            self.log_scale.fill_(float(torch.log(torch.tensor(float(kappa)))))
        self.log_scale.requires_grad_(learn)

    def load_state_dict(self, state, strict=True):
        state = dict(state)
        state.setdefault("log_scale", torch.zeros(()))       # Stage-1 files written before v2
        return super().load_state_dict(state, strict=strict)

    def last_layer_params(self):
        return [p for m in self.members for p in m.out.parameters()]
