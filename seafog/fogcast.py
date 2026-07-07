"""FogCast: causal temporal model for multi-horizon sea-fog onset nowcasting.

Reads a lookback window of MWR scalar features (B, W, F) at 2-min cadence and
predicts P(vis<1km) at several lead times h. A causal dilated TCN gives each
window a representation at time t (last step), shared trunk -> one logit per
horizon. Causality: left-padding only, so step t never sees the future.

Why temporal beats a static classifier: onset is a *trajectory* (RH climbing,
inversion forming, LWC appearing) that an instantaneous feature vector cannot
express. Eager mode, pure torch.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class CausalConv1d(nn.Module):
    def __init__(self, cin, cout, k, dilation):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(cin, cout, k, dilation=dilation)

    def forward(self, x):                      # x: (B, C, T)
        return self.conv(nn.functional.pad(x, (self.pad, 0)))


class TCNBlock(nn.Module):
    def __init__(self, c, k, dilation):
        super().__init__()
        self.net = nn.Sequential(
            CausalConv1d(c, c, k, dilation), nn.BatchNorm1d(c), nn.GELU(),
            CausalConv1d(c, c, k, dilation), nn.BatchNorm1d(c), nn.GELU())

    def forward(self, x):
        return x + self.net(x)


class FogCast(nn.Module):
    def __init__(self, n_feat: int, n_horizons: int, width: int = 64,
                 k: int = 3, dilations=(1, 2, 4, 8)):
        super().__init__()
        self.inp = nn.Conv1d(n_feat, width, 1)
        self.blocks = nn.Sequential(*[TCNBlock(width, k, d) for d in dilations])
        self.trunk = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Dropout(0.2))
        self.heads = nn.Linear(width, n_horizons)

    def forward(self, x):                      # x: (B, W, F)
        z = self.inp(x.transpose(1, 2))        # (B, width, W)
        z = self.blocks(z)
        feat = z[:, :, -1]                     # representation at time t (causal)
        return self.heads(self.trunk(feat))    # (B, n_horizons) logits
