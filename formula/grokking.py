#!/usr/bin/env python3
"""
背答案 vs 找到公式 (memorizing vs finding the rule).

A tiny transformer (1 layer, ~0.2M weights) learns "a + b (mod P)" from only part of all
P*P pairs. We track accuracy on the practice pairs it trains on, and on pairs it has never
seen. A rule-finder scores well on unseen pairs; a memorizer does not.

We also take the Fourier spectrum of its number embeddings: how much of the embedding's
energy sits in each "frequency". Known result (grokking literature): once the network
generalizes, a few frequencies dominate, i.e. it computes the sum with a handful of waves.

Usage:
  python formula/grokking.py [--p 97] [--frac 0.4] [--steps 25000] [--seed 0]
Writes formula/results/grokking_p<P>.json
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent


class Block(nn.Module):
    def __init__(self, d, heads, d_mlp):
        super().__init__()
        self.att = nn.MultiheadAttention(d, heads, batch_first=True, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, d_mlp), nn.ReLU(), nn.Linear(d_mlp, d))

    def forward(self, x):
        n = x.shape[1]
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool), 1)
        a, _ = self.att(x, x, x, attn_mask=mask, need_weights=False)
        x = x + a
        return x + self.mlp(x)


class Tiny(nn.Module):
    def __init__(self, p, d=128, heads=4, d_mlp=512):
        super().__init__()
        self.emb = nn.Embedding(p + 1, d)          # numbers 0..p-1 and "="
        self.pos = nn.Parameter(torch.randn(3, d) * 0.02)
        self.block = Block(d, heads, d_mlp)
        self.out = nn.Linear(d, p, bias=False)

    def forward(self, x):
        return self.out(self.block(self.emb(x) + self.pos)[:, -1])


def spectrum(model, p):
    """Energy of the number embeddings at each frequency 1..p//2, normalized to sum 1."""
    w = model.emb.weight[:p].detach()
    f = torch.fft.rfft(w, dim=0)                    # (p//2+1, d)
    e = (f.abs() ** 2).sum(dim=1)[1:]               # drop frequency 0 (the average)
    return (e / e.sum()).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, default=97)
    ap.add_argument("--frac", type=float, default=0.4)
    ap.add_argument("--steps", type=int, default=25000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    p = args.p

    a, b = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
    x = torch.stack([a.flatten(), b.flatten(), torch.full((p * p,), p)], dim=1)
    y = (a.flatten() + b.flatten()) % p
    perm = torch.randperm(p * p)
    n_train = int(args.frac * p * p)
    tr, te = perm[:n_train], perm[n_train:]

    model = Tiny(p)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1.0, betas=(0.9, 0.98))
    log, memorized_at, memorized_spec, found_at = [], None, None, None
    start_spec = spectrum(model, p)
    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = 1e-3 * min(1.0, step / 10)
        loss = F.cross_entropy(model(x[tr]), y[tr])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == 1:
            with torch.no_grad():
                train_acc = (model(x[tr]).argmax(-1) == y[tr]).float().mean().item()
                test_acc = (model(x[te]).argmax(-1) == y[te]).float().mean().item()
            log.append({"step": step, "train_acc": round(train_acc, 4), "test_acc": round(test_acc, 4),
                        "loss": round(loss.item(), 5)})
            if memorized_at is None and train_acc >= 0.999:
                memorized_at, memorized_spec = step, spectrum(model, p)
            if found_at is None and test_acc >= 0.99:
                found_at = step
            print(f"step {step:6d}  practice {train_acc:6.1%}  unseen {test_acc:6.1%}  loss {loss.item():.4f}", flush=True)
            if found_at and step >= found_at + 1500:
                break

    out = {
        "task": f"(a + b) mod {p}", "train_pairs": n_train, "unseen_pairs": p * p - n_train,
        "params": sum(q.numel() for q in model.parameters()),
        "memorized_at": memorized_at, "formula_found_at": found_at,
        "seconds": round(time.perf_counter() - t0, 1), "log": log,
        "spectrum_start": start_spec, "spectrum_memorized": memorized_spec, "spectrum_end": spectrum(model, p),
        "settings": vars(args),
    }
    path = HERE / "results" / f"grokking_p{p}.json"
    path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"memorized at {memorized_at}, formula found at {found_at}, saved {path}")


if __name__ == "__main__":
    main()
