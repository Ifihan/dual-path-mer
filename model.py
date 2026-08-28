"""PhaseDisentangledMER: shared encoder + AU positioning + phase attention (shared/disentangled) + fusion.

Input per sample: (2, 3, 28, 28) = [contraction, relaxation] x [u, v, strain] x 28x28.
The encoder, AU positioning, and cross-phase fusion are held fixed across variants; the
only thing that changes between baseline and contribution is the phase-attention stage.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from regions import au_masks, uniform_masks


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, ctx=None):
        # Self-attention if ctx is None, else cross-attention (query x, key/value ctx).
        ctx = x if ctx is None else ctx
        B, N, D = x.shape
        h = self.heads
        q = self.qkv(x)[..., :D]
        kv = self.qkv(ctx)[..., D:]
        k, v = kv[..., :D], kv[..., D:]
        q, k, v = (t.reshape(B, -1, h, D // h).transpose(1, 2) for t in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(B, N, D)
        return self.proj(out)


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(),
                                 nn.Linear(dim * mlp_ratio, dim))

    def forward(self, x, ctx=None):
        x = x + self.attn(self.n1(x), None if ctx is None else self.n1(ctx))
        return x + self.mlp(self.n2(x))


def _windows(x, s, w):
    # (B, s*s, D) -> (B*nw, w*w, D); returns tokens and grid dims.
    B, _, D = x.shape
    n = s // w
    x = x.reshape(B, n, w, n, w, D).permute(0, 1, 3, 2, 4, 5).reshape(B * n * n, w * w, D)
    return x, n


def _unwindows(x, B, s, w, n, D):
    return x.reshape(B, n, n, w, w, D).permute(0, 1, 3, 2, 4, 5).reshape(B, s * s, D)


class Encoder(nn.Module):
    """Lean HTNet-style hierarchical windowed-attention encoder (shared across phases)."""

    def __init__(self, dim, heads, depth=2, patch=2, in_res=28, window=7):
        super().__init__()
        self.s = in_res // patch          # token grid (14)
        self.w = window
        self.embed = nn.Conv2d(3, dim, patch, patch)
        self.pos = nn.Parameter(torch.zeros(1, self.s * self.s, dim))
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])

    def forward(self, x):
        B = x.shape[0]
        x = self.embed(x).flatten(2).transpose(1, 2) + self.pos   # (B, s*s, D)
        for blk in self.blocks:
            xw, n = _windows(x, self.s, self.w)
            xw = blk(xw)
            x = _unwindows(xw, B, self.s, self.w, n, x.shape[-1])
        return x.transpose(1, 2).reshape(B, -1, self.s, self.s)    # (B, D, s, s)


class AUPositioning(nn.Module):
    """Pool encoder features into region tokens, weighted by motion (softmax) or learned."""

    def __init__(self, dim, heads, kind="au", positioner="softmax", tau=0.1, grid_res=14):
        super().__init__()
        masks = au_masks(grid_res) if kind == "au" else uniform_masks(grid_res)
        self.register_buffer("masks", torch.tensor(masks, dtype=torch.float32))
        self.positioner, self.tau = positioner, tau
        self.n_regions = self.masks.shape[0]
        if positioner == "learned":
            self.query = nn.Parameter(torch.randn(1, self.n_regions, dim) * 0.02)
            self.cross = Block(dim, heads)

    def forward(self, feat, flow):
        # feat: (B, D, s, s) encoder map; flow: (B, 3, 28, 28) raw phase input.
        B, D, s, _ = feat.shape
        m = self.masks.view(self.n_regions, -1)                    # (R, s*s)
        f = feat.reshape(B, D, -1)
        pooled = torch.einsum("bdn,rn->brd", f, m) / m.sum(1).clamp(min=1).view(1, -1, 1)  # (B, R, D)
        if self.positioner == "learned":
            tokens = feat.flatten(2).transpose(1, 2)               # (B, s*s, D)
            return self.cross(self.query.expand(B, -1, -1), tokens)
        w = self._motion_weights(flow, s)                          # (B, R)
        return pooled * w.unsqueeze(-1)

    def _motion_weights(self, flow, s):
        uv = F.interpolate(flow[:, :2], size=s, mode="bilinear", align_corners=False)
        mag = torch.sqrt(uv[:, 0] ** 2 + uv[:, 1] ** 2).reshape(flow.shape[0], -1)  # (B, s*s)
        m = self.masks.view(self.n_regions, -1)
        region_mag = torch.einsum("bn,rn->br", mag, m) / m.sum(1).clamp(min=1)
        return torch.softmax(region_mag / self.tau, dim=1)


class PhaseAttention(nn.Module):
    """Attention stage: the locus of the experiment (shared / disentangled / shared_wide)."""

    def __init__(self, dim, heads, mode="disentangled", depth=2):
        super().__init__()
        self.mode = mode
        d = depth * 2 if mode == "shared_wide" else depth       # capacity control
        self.c = nn.ModuleList([Block(dim, heads) for _ in range(d)])
        self.r = self.c if mode != "disentangled" else \
            nn.ModuleList([Block(dim, heads) for _ in range(depth)])

    def forward(self, tc, tr):
        for blk in self.c:
            tc = blk(tc)
        for blk in self.r:
            tr = blk(tr)
        return tc, tr


class CrossPhase(nn.Module):
    def __init__(self, dim, heads, depth=1, enabled=True):
        super().__init__()
        self.enabled = enabled
        self.phase_emb = nn.Parameter(torch.zeros(2, dim))
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)]) if enabled else None

    def forward(self, hc, hr):
        x = torch.cat([hc + self.phase_emb[0], hr + self.phase_emb[1]], dim=1)
        if self.enabled:
            for blk in self.blocks:
                x = blk(x)
        return x


class PhaseDisentangledMER(nn.Module):
    def __init__(self, dim=64, heads=4, n_classes=3, region_kind="au",
                 positioner="softmax", phase_mode="disentangled", cross_phase=True, tau=0.1):
        super().__init__()
        self.encoder = Encoder(dim, heads)
        self.pos = AUPositioning(dim, heads, region_kind, positioner, tau, self.encoder.s)
        self.phase = PhaseAttention(dim, heads, phase_mode)
        self.fusion = CrossPhase(dim, heads, enabled=cross_phase)
        self.head = nn.Linear(dim, n_classes)

    def forward(self, x):
        # x: (B, 2, 3, 28, 28).
        xc, xr = x[:, 0], x[:, 1]
        fc, fr = self.encoder(xc), self.encoder(xr)
        tc, tr = self.pos(fc, xc), self.pos(fr, xr)
        hc, hr = self.phase(tc, tr)
        fused = self.fusion(hc, hr)
        return self.head(fused.mean(1))


def n_params(m):
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    x = torch.randn(4, 2, 3, 28, 28)
    for mode in ["shared", "disentangled", "shared_wide"]:
        for pos in ["softmax", "learned"]:
            for kind in ["au", "uniform"]:
                m = PhaseDisentangledMER(region_kind=kind, positioner=pos, phase_mode=mode)
                y = m(x)
                if pos == "softmax" and kind == "au":
                    print(f"{mode:12s} {pos:8s} {kind}: out {tuple(y.shape)} "
                          f"params {n_params(m):,}")
    assert y.shape == (4, 3)
    print("all variants forward OK")
