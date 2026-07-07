"""FogVisNet: mask-aware MWR x radar profile fusion -> visibility regression + severity.

Architecture:
  - separate 1D-CNN encoders over height for each modality (MWR T/RH/LWC/VD x83,
    radar Z/LDR x50); NaN handled explicitly via a validity-mask channel, never imputed;
  - radar branch is dropout-able (radar absent ~13% of samples + augmentation) so the
    model degrades gracefully to MWR-only;
  - fusion = concat latents (+radar_ok flag) -> MLP -> two heads:
      reg head    : standardized log10(visibility)
      severity head: 4-class {<500, 500-1000, 1000-10000, >=10000 m}
Eager mode. Pure torch, no project deps.
"""
from __future__ import annotations

import torch
import torch.nn as nn

SEVERITY_EDGES = (500.0, 1000.0, 10000.0)   # -> 4 classes


def severity_class(vis_m: torch.Tensor) -> torch.Tensor:
    """visibility (m) -> class id 0..3 (0=densest fog)."""
    c = torch.zeros_like(vis_m, dtype=torch.long)
    for e in SEVERITY_EDGES:
        c = c + (vis_m >= e).long()
    return c


class ProfileEncoder(nn.Module):
    """1D-CNN over height. Input (B, L, C) values + same-shape finite mask.

    Channels fed to conv = [normalized value (NaN->0)] concat [validity mask],
    so 'missing' is a first-class signal (critical for the radar blind zone)."""

    def __init__(self, n_ch: int, width: int = 48, out_dim: int = 64, depth: int = 3):
        super().__init__()
        cin = n_ch * 2
        layers: list[nn.Module] = []
        c = cin
        for i in range(depth):
            layers += [nn.Conv1d(c, width, kernel_size=3, padding=1),
                       nn.BatchNorm1d(width), nn.GELU()]
            c = width
        self.conv = nn.Sequential(*layers)
        self.head = nn.Linear(width * 2, out_dim)   # avg+max pool

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x,(mask): (B, L, C). mask=1 where finite.
        v = torch.nan_to_num(x, nan=0.0) * mask
        z = torch.cat([v, mask], dim=-1).transpose(1, 2)   # (B, 2C, L)
        h = self.conv(z)                                    # (B, width, L)
        feat = torch.cat([h.mean(-1), h.amax(-1)], dim=-1)  # (B, 2*width)
        return self.head(feat)


class FogVisNet(nn.Module):
    def __init__(self, n_mwr_ch: int = 4, n_radar_ch: int = 2, n_scalar: int = 0,
                 d_mwr: int = 64, d_radar: int = 32, d_fuse: int = 96,
                 radar_drop: float = 0.3):
        super().__init__()
        self.mwr = ProfileEncoder(n_mwr_ch, width=48, out_dim=d_mwr)
        self.radar = ProfileEncoder(n_radar_ch, width=32, out_dim=d_radar)
        self.radar_drop = radar_drop
        self.n_scalar = n_scalar
        self.fuse = nn.Sequential(
            nn.Linear(d_mwr + d_radar + 1 + n_scalar, d_fuse), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(d_fuse, d_fuse), nn.GELU())
        self.reg_head = nn.Linear(d_fuse, 1)
        self.sev_head = nn.Linear(d_fuse, len(SEVERITY_EDGES) + 1)

    def forward(self, mwr_x, mwr_m, radar_x, radar_m, radar_ok, scalar=None):
        zm = self.mwr(mwr_x, mwr_m)
        zr = self.radar(radar_x, radar_m)
        ok = radar_ok.float().view(-1, 1)
        if self.training and self.radar_drop > 0:
            keep = (torch.rand_like(ok) > self.radar_drop).float()
            zr = zr * keep
            ok = ok * keep
        zr = zr * ok                                  # zero radar latent when absent
        parts = [zm, zr, ok]
        if self.n_scalar and scalar is not None:
            parts.append(scalar)
        h = self.fuse(torch.cat(parts, dim=-1))
        return self.reg_head(h).squeeze(-1), self.sev_head(h)
