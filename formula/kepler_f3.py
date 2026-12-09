#!/usr/bin/env python3
"""
Experiment F3: Discovering a Cosmic Law (Kepler's Third Law: T = a^(3/2))
-------------------------------------------------------------------------
Compares two approaches trained ONLY on the 4 inner rocky planets
(Mercury, Venus, Earth, Mars; a <= 1.52 AU) and tested on 6 UNSEEN outer
bodies (Ceres, Jupiter, Saturn, Uranus, Neptune, Pluto; a up to 39.48 AU):

  1. Memorizer (Neural Network MLP, ~4,481 weights):
     Fits the 4 inner planets to ~0% error, then extrapolates to outer planets.
  2. Formula Finder (Symbolic Regression via expression-tree search with MDL
     simplicity penalty — built from basic ops +, -, *, /, sq, sqrt; NO
     hardcoded 1.5 exponent!):
     Searches for the shortest formula explaining the 4 inner planets, then
     extrapolates to the 6 unseen outer bodies.

We run both on:
  (A) Clean NASA orbital data
  (B) Noisy data (+1% Gaussian measurement noise on training planets)

Usage:
  python formula/kepler_f3.py
Writes:
  formula/results/kepler_f3.json
"""

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Tuple

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent

# Real NASA semi-major axis a (AU) and orbital period T (Earth years)
INNER_TRAIN = [
    ("水星 Mercury", 0.3871, 0.2408),
    ("金星 Venus", 0.7233, 0.6152),
    ("地球 Earth", 1.0000, 1.0000),
    ("火星 Mars", 1.5237, 1.8808),
]

OUTER_UNSEEN = [
    ("穀神星 Ceres", 2.7675, 4.6040),
    ("木星 Jupiter", 5.2044, 11.8626),
    ("土星 Saturn", 9.5826, 29.4475),
    ("天王星 Uranus", 19.2184, 84.0168),
    ("海王星 Neptune", 30.1104, 164.7913),
    ("冥王星 Pluto", 39.4820, 247.9400),
]


# ---------------------------------------------------------------------------
# 1. Memorizer: Standard MLP Neural Network
# ---------------------------------------------------------------------------
class MemorizerMLP(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x)


def run_mlp(a_tr, t_tr, a_te, t_te, seed=0, steps=4000):
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    model = MemorizerMLP(hidden=64)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)

    x_tr = torch.tensor(a_tr, dtype=torch.float32).unsqueeze(1)
    y_tr = torch.tensor(t_tr, dtype=torch.float32).unsqueeze(1)
    x_te = torch.tensor(a_te, dtype=torch.float32).unsqueeze(1)

    for _ in range(steps):
        pred = model(x_tr)
        loss = ((pred - y_tr) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    elapsed = time.perf_counter() - t0
    with torch.no_grad():
        pred_tr = model(x_tr).squeeze(1).numpy()
        pred_te = model(x_te).squeeze(1).numpy()

    tr_mape = float(np.mean(np.abs(pred_tr - t_tr) / t_tr) * 100.0)
    te_mape = float(np.mean(np.abs(pred_te - t_te) / t_te) * 100.0)
    return {
        "params": n_params,
        "seconds": round(elapsed, 3),
        "train_mape_pct": round(tr_mape, 4),
        "unseen_mape_pct": round(te_mape, 4),
        "unseen_preds": [round(float(v), 4) for v in pred_te],
    }


# ---------------------------------------------------------------------------
# 2. Formula Finder: Pure Symbolic Regression (Bottom-up Expression Search)
#    Primitives: variable 'a', constant 1, unary {sqrt, sq, inv}, binary {+, -, *, /}
#    Objective: Relative MSE + Occam's Razor complexity penalty (MDL)
# ---------------------------------------------------------------------------
@dataclass
class Expr:
    code: str
    complexity: int
    vals_tr: np.ndarray
    fn: Callable[[np.ndarray], np.ndarray]


def safe_div(x, y):
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(np.abs(y) > 1e-8, x / y, np.nan)
    return out


def safe_sqrt(x):
    with np.errstate(invalid="ignore"):
        return np.where(x >= 0, np.sqrt(np.maximum(x, 0.0)), np.nan)


def safe_sq(x):
    with np.errstate(over="ignore"):
        return np.where(np.abs(x) < 1e6, x * x, np.nan)


def run_symbolic_search(a_tr, t_tr, a_te, t_te, max_complexity=5, occam_weight=1e-4):
    """
    Enumerative / beam symbolic search over expression trees up to max_complexity.
    NO exponent 1.5 is given; the searcher must compose it from basic ops (e.g. a * sqrt(a)
    or sqrt(a^2 * a)) and fit a single optional scale constant c via least squares.
    """
    t0 = time.perf_counter()
    # Deduplicate semantically identical expressions on training points
    seen = set()
    pool: List[Expr] = []

    def try_add(expr: Expr):
        if not np.all(np.isfinite(expr.vals_tr)):
            return
        if np.max(np.abs(expr.vals_tr)) > 1e6:
            return
        sig = tuple(np.round(expr.vals_tr, 6).tolist())
        if sig in seen:
            return
        seen.add(sig)
        pool.append(expr)

    # Depth 1 primitives (only input 'a' and constant '1')
    try_add(Expr("a", 1, a_tr.copy(), lambda x: x))
    try_add(Expr("1", 1, np.ones_like(a_tr), lambda x: np.ones_like(x)))

    unary_ops = [
        ("sqrt", safe_sqrt, lambda s: f"sqrt({s})"),
        ("sq", safe_sq, lambda s: f"({s})^2"),
        ("inv", lambda v: safe_div(1.0, v), lambda s: f"(1/{s})"),
    ]
    binary_ops = [
        ("+", lambda x, y: x + y, lambda a, b: f"({a} + {b})"),
        ("-", lambda x, y: x - y, lambda a, b: f"({a} - {b})"),
        ("*", lambda x, y: x * y, lambda a, b: f"({a} * {b})"),
        ("/", safe_div, lambda a, b: f"({a} / {b})"),
    ]

    # Grow expression pool level by level by complexity
    for target_c in range(2, max_complexity + 1):
        snapshot = list(pool)
        # Unary on complexity (target_c - 1)
        for e in snapshot:
            if e.complexity == target_c - 1:
                for _, op_fn, fmt in unary_ops:
                    vals = op_fn(e.vals_tr)
                    f_prev = e.fn
                    try_add(Expr(fmt(e.code), target_c, vals, lambda x, f=f_prev, g=op_fn: g(f(x))))
        # Binary on c1 + c2 + 1 == target_c
        for i, e1 in enumerate(snapshot):
            for j, e2 in enumerate(snapshot):
                if e1.complexity + e2.complexity + 1 != target_c:
                    continue
                for sym, op_fn, fmt in binary_ops:
                    if sym in ("+", "*") and j < i:
                        continue  # commutative symmetry
                    vals = op_fn(e1.vals_tr, e2.vals_tr)
                    f1, f2 = e1.fn, e2.fn
                    try_add(Expr(fmt(e1.code, e2.code), target_c, vals, lambda x, a=f1, b=f2, g=op_fn: g(a(x), b(x))))

    # Score every candidate with MDL: relative MSE + occam_weight * complexity
    # Also test fitting a single proportionality constant c (T = c * f(a))
    best = None
    for e in pool:
        # 1) Unscaled: T = f(a)
        rel_err = np.mean(((e.vals_tr - t_tr) / t_tr) ** 2)
        mdl = float(rel_err + occam_weight * e.complexity)
        cand = (mdl, e.code, e.complexity, 1.0, e)
        if best is None or cand[0] < best[0]:
            best = cand

        # 2) Scaled: T = c * f(a) (adds +1 complexity for the fitted constant)
        denom = float(np.sum((e.vals_tr / t_tr) ** 2))
        if denom > 1e-12:
            c = float(np.sum((e.vals_tr / t_tr)) / denom)
            if np.isfinite(c) and abs(c - 1.0) > 1e-3:
                rel_err_c = np.mean(((c * e.vals_tr - t_tr) / t_tr) ** 2)
                mdl_c = float(rel_err_c + occam_weight * (e.complexity + 1))
                cand_c = (mdl_c, f"{c:.4f} * {e.code}", e.complexity + 1, c, e)
                if cand_c[0] < best[0]:
                    best = cand_c

    elapsed = time.perf_counter() - t0
    _, best_formula, best_comp, scale_c, best_expr = best
    pred_tr = scale_c * best_expr.fn(a_tr)
    pred_te = scale_c * best_expr.fn(a_te)
    tr_mape = float(np.mean(np.abs(pred_tr - t_tr) / t_tr) * 100.0)
    te_mape = float(np.mean(np.abs(pred_te - t_te) / t_te) * 100.0)

    return {
        "candidates_searched": len(pool),
        "seconds": round(elapsed, 3),
        "formula": best_formula,
        "formula_length": best_comp,
        "train_mape_pct": round(tr_mape, 4),
        "unseen_mape_pct": round(te_mape, 4),
        "unseen_preds": [round(float(v), 4) for v in pred_te],
    }


def run_suite(noise_pct: float = 0.0, seed: int = 42):
    rng = np.random.default_rng(seed)
    a_tr = np.array([row[1] for row in INNER_TRAIN], dtype=np.float64)
    t_tr_clean = np.array([row[2] for row in INNER_TRAIN], dtype=np.float64)
    if noise_pct > 0:
        t_tr = t_tr_clean * (1.0 + rng.normal(0.0, noise_pct / 100.0, size=len(t_tr_clean)))
    else:
        t_tr = t_tr_clean.copy()

    a_te = np.array([row[1] for row in OUTER_UNSEEN], dtype=np.float64)
    t_te = np.array([row[2] for row in OUTER_UNSEEN], dtype=np.float64)

    mlp_res = run_mlp(a_tr, t_tr, a_te, t_te, seed=seed)
    sym_res = run_symbolic_search(a_tr, t_tr, a_te, t_te, max_complexity=5, occam_weight=5e-4)

    return {
        "noise_pct": noise_pct,
        "train_T_used": [round(float(v), 4) for v in t_tr],
        "mlp": mlp_res,
        "symbolic": sym_res,
    }


def main():
    clean = run_suite(noise_pct=0.0, seed=42)
    noisy = run_suite(noise_pct=1.0, seed=42)

    out = {
        "task": "Kepler's Third Law (train: 4 inner planets, unseen test: 6 outer solar system bodies)",
        "train_bodies": [r[0] for r in INNER_TRAIN],
        "unseen_bodies": [{"name": r[0], "a_AU": r[1], "true_T_yr": r[2]} for r in OUTER_UNSEEN],
        "clean": clean,
        "noisy_1pct": noisy,
    }

    res_path = HERE / "results" / "kepler_f3.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    for label, block in [("乾淨數據 (0% 雜訊)", clean), ("含觀測雜訊 (1% 雜訊)", noisy)]:
        print(f"\n=== {label} ===")
        m, s = block["mlp"], block["symbolic"]
        print(f"  [背表格網路 MLP ({m['params']} 參數, {m['seconds']}s)]")
        print(f"    內側 4 星誤差: {m['train_mape_pct']:.3f}%  |  外側 6 星(沒見過)誤差: {m['unseen_mape_pct']:.2f}%")
        print(f"  [找公式搜尋器 Symbolic ({s['candidates_searched']} 候選, {s['seconds']}s)]")
        print(f"    找到公式: T = {s['formula']} (長度={s['formula_length']})")
        print(f"    內側 4 星誤差: {s['train_mape_pct']:.3f}%  |  外側 6 星(沒見過)誤差: {s['unseen_mape_pct']:.2f}%")

    print("\n--- 外側 6 顆沒見過的天體預測對照 (乾淨數據) ---")
    print(f"{'天體':<16} | {'真實週期(年)':>12} | {'背表格網路預測':>14} | {'找公式預測':>12}")
    print("-" * 64)
    for idx, (name, _, true_t) in enumerate(OUTER_UNSEEN):
        mp = clean["mlp"]["unseen_preds"][idx]
        sp = clean["symbolic"]["unseen_preds"][idx]
        print(f"{name:<16} | {true_t:>12.2f} | {mp:>14.2f} | {sp:>12.2f}")

    print(f"\nSaved to {res_path}")


if __name__ == "__main__":
    main()
