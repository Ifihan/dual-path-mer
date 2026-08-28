"""CausalNet-style baseline on our identical two-phase flow, under our LOSO/nested-val harness.

Faithful reconstruction of CausalNet's mechanism (Zhang et al. 2025c): the two phases are
processed with a single shared encoder + AU positioning, then a bidirectional causal block
(forward + backward temporal cross-attention) and causal relation mining, as described in the
paper. Reuses our encoder/positioning so only the phase-interaction differs from PhaseDisentangledMER.
For reproducing their *published* numbers, run the actual repo (code/CausalNet) on its own
precomputed flow separately.
"""
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CFG
from model import Encoder, AUPositioning, Block, n_params


class RelationMining(nn.Module):
    # q from forward path, k from backward path, v from their sum (CausalNet CausalRelationMining).
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v = (nn.Linear(dim, dim) for _ in range(3))
        self.proj = nn.Linear(dim, dim)

    def forward(self, y_for, y_back):
        B, N, D = y_for.shape
        h = self.heads
        q, k, v = self.q(y_for), self.k(y_back), self.v(y_back + y_for)
        q, k, v = (t.reshape(B, N, h, D // h).transpose(1, 2) for t in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)
        return self.proj(out)


class CausalNetBaseline(nn.Module):
    def __init__(self, dim=64, heads=4, n_classes=3, tau=0.1):
        super().__init__()
        self.encoder = Encoder(dim, heads)
        self.pos = AUPositioning(dim, heads, "au", "softmax", tau, self.encoder.s)
        self.forward_attn = Block(dim, heads)   # relaxation attends to contraction
        self.backward_attn = Block(dim, heads)  # contraction attends to relaxation
        self.relation = RelationMining(dim, heads)
        self.head = nn.Linear(dim, n_classes)

    def forward(self, x):
        xc, xr = x[:, 0], x[:, 1]
        tc = self.pos(self.encoder(xc), xc)
        tr = self.pos(self.encoder(xr), xr)
        h_for = self.forward_attn(tr, tc)       # forward temporal direction
        h_back = self.backward_attn(tc, tr)     # backward temporal direction
        mined = self.relation(h_for, h_back)
        z = torch.cat([mined, h_for, h_back], dim=1).mean(1)
        return self.head(z)


def build_model():
    return CausalNetBaseline()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=int, default=CFG.n_seeds)
    ap.add_argument("--max_epochs", type=int, default=CFG.max_epochs)
    args = ap.parse_args()
    if args.smoke:
        m = CausalNetBaseline()
        y = m(torch.randn(4, 2, 3, 28, 28))
        print(f"CausalNetBaseline out {tuple(y.shape)} params {n_params(m):,}")
    else:
        from train import run_loso
        CFG.max_epochs = args.max_epochs
        for seed in range(args.seeds):
            run_loso(CFG, build_model, seed, "causalnet_baseline")
