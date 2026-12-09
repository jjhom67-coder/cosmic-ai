#!/usr/bin/env python3
"""
Vertical Integration Router Prototype (3-Tier Brain-Inspired Architecture)
------------------------------------------------------------------------
Tier 0 (Spinal Reflex / Mini-Model Early Exit):
    If mini-model mid-layer Logit Lens entropy < H_exit and stability holds,
    exit early without running deep layers or calling external systems.

Tier 1 (Hippocampus / On-Demand Knowledge Base Lookup):
    If the query contains factual/entity signals OR mini-model shows high
    uncertainty (entropy > H_kb) in factual layers, query external KB (O(1)/ANN)
    and inject retrieved evidence into the mini-model before final decoding.

Tier 2 (Prefrontal Cortex / Smart Large Model Escalation):
    If the query requires multi-step reasoning / exhibits high conflict or
    low confidence even after KB check (or triggers reasoning-trap detector),
    escalate vertically to the Smart Large Model (Teacher/Cortex), and
    optionally distill the verified reasoning pattern back into Tier 1 cache.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass
class RouteDecision:
    route: str  # "EARLY_EXIT_MINI" | "MINI_PLUS_KB" | "ESCALATE_LARGE_MODEL"
    reason: str
    estimated_compute_ratio: float  # relative to always calling Large Model (1.0)


# Minimal local knowledge base (simulating Engram / Vector DB / Host RAM lookup)
EXTERNAL_KB: Dict[str, str] = {
    "台灣最高的山": "玉山（海拔 3,952 公尺）",
    "光速": "真空中光速約為 299,792 公里/秒（約每秒 30 萬公里）",
    "Attention Is All You Need": "2017 年原始 Transformer 基礎架構的 Encoder 與 Decoder 各有 6 層（N=6）",
    "原子序 79": "原子序 79 的化學元素是金（Gold，元素符號 Au）",
}


def lookup_kb(prompt: str) -> Optional[Tuple[str, str]]:
    for key, fact in EXTERNAL_KB.items():
        if key.lower() in prompt.lower():
            return key, fact
    return None


def decide_vertical_route(
    prompt: str,
    convergence_layer: int,
    num_layers: int,
    final_entropy: float,
    final_top1_prob: float,
    early_exit_entropy_thresh: float = 0.35,
    kb_entropy_thresh: float = 1.0,
) -> RouteDecision:
    """
    Hybrid vertical gating combining:
      1. Internal neural signals (convergence depth, entropy, top-1 probability)
      2. Explicit KB hit detection (on-demand memory retrieval)
      3. Multi-step / trap reasoning heuristic (prevents confident hallucinations in System 1)
    """
    kb_hit = lookup_kb(prompt)

    # Multi-step quantitative/logical constraint markers (System-2 triggers)
    reasoning_markers = ["總共", "比", "如果", "需要幾", "請問", "假設", "推論"]
    reasoning_score = sum(1 for m in reasoning_markers if m in prompt)

    # Rule 1: High reasoning complexity -> Escalate directly to Smart Large Model
    # Crucial finding from empirical diff: mini models can be *confidently wrong*
    # (low entropy!) on System-2 traps like the Bat-and-Ball problem.
    if reasoning_score >= 2:
        return RouteDecision(
            route="ESCALATE_LARGE_MODEL",
            reason=f"System-2 推理特徵觸發 (score={reasoning_score})，防止迷你模型高信心直覺陷阱",
            estimated_compute_ratio=1.0,
        )

    # Rule 2: Explicit KB match OR medium/high uncertainty -> On-demand KB lookup + Mini Model
    if kb_hit is not None or final_entropy > kb_entropy_thresh or final_top1_prob < 0.65:
        hit_desc = f"命中知識庫 key={kb_hit[0]!r}" if kb_hit else f"高不確定性 (H={final_entropy:.2f})"
        return RouteDecision(
            route="MINI_PLUS_KB",
            reason=f"{hit_desc} -> 觸發外部知識庫讀取並注入迷你模型",
            estimated_compute_ratio=0.08,
        )

    # Rule 3: Low entropy & early convergence -> Mini Model Early Exit
    if final_entropy <= early_exit_entropy_thresh and convergence_layer <= int(num_layers * 0.85):
        depth_ratio = convergence_layer / num_layers
        return RouteDecision(
            route="EARLY_EXIT_MINI",
            reason=f"第 {convergence_layer}/{num_layers} 層即收斂且熵值極低 (H={final_entropy:.2f}) -> 提早退出",
            estimated_compute_ratio=round(0.03 * depth_ratio, 4),
        )

    # Default fallback: Mini Model full pass
    return RouteDecision(
        route="MINI_FULL",
        reason=f"中低風險一般查詢 (H={final_entropy:.2f}, P1={final_top1_prob:.2f}) -> 迷你模型完整層處理",
        estimated_compute_ratio=0.05,
    )


if __name__ == "__main__":
    import json
    from pathlib import Path

    res_path = Path("/home/antigravity/brain_ai_lab/results_qwen05b.json")
    if not res_path.exists():
        print("results_qwen05b.json not found yet. Run compare_and_analyze.py first.")
        raise SystemExit(1)

    data = json.loads(res_path.read_text(encoding="utf-8"))
    total_compute = 0.0
    print("=== Vertical Integration Router Simulation ===\n")
    for c in data["cases"]:
        dec = decide_vertical_route(
            prompt=c["prompt"],
            convergence_layer=c["convergence_layer"],
            num_layers=c["num_layers"],
            final_entropy=c["final_entropy"],
            final_top1_prob=c["final_top1_prob"],
        )
        total_compute += dec.estimated_compute_ratio
        print(
            f"[{c['id']}] Mini={c['mini_verdict']:10s} | Route={dec.route:20s} "
            f"| Cost={dec.estimated_compute_ratio:.3f} | {dec.reason}"
        )
    avg_cost = total_compute / len(data["cases"])
    print(f"\nAverage relative compute vs always-Large-Model: {avg_cost*100:.1f}% (Speedup/Saving: {(1-avg_cost)*100:.1f}%)")
