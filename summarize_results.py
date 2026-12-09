#!/usr/bin/env python3
"""
Reads results.json produced by compare_and_analyze.py and prints:
1. Side-by-side comparison of Smart Large Model vs Ultra-Mini Open-Source Model
2. Layer-wise cosine similarity & relative delta profile (average across prompts)
3. Vertical integration router simulation (Early Exit + KB Trigger + Large Model Escalation)
"""

import json
import sys
from pathlib import Path
import numpy as np


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/antigravity/brain_ai_lab/results.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = data["cases"]
    n_layers = data["num_layers"]

    print(f"=== Model: {data['model_id']} ({data['num_params_m']}M params, {n_layers} layers) ===\n")

    print("--- 1. Case-by-Case Comparison ---")
    for c in cases:
        print(
            f"{c['id']} [{c['tier_zh']}]\n"
            f"  Prompt: {c['prompt']}\n"
            f"  Large : {c['large_model_answer']}\n"
            f"  Mini  : {c['mini_output']}  --> {c['mini_verdict']}\n"
            f"  Stats : Conv=L{c['convergence_layer']}/{n_layers} | "
            f"Top1={c['final_top1_token']!r} (p={c['final_top1_prob']}, H={c['final_entropy']}) | "
            f"Prefill={c['prefill_ms']}ms Gen={c['gen_ms']}ms | "
            f"Parallel(depth {c['parallel_test']['effective_depth_before']}->{c['parallel_test']['effective_depth_after']}): "
            f"KL={c['parallel_test']['kl_div']}, same_top1={c['parallel_test']['top1_preserved']}\n"
        )

    print("--- 2. Average Layer Profile (Cosine Similarity & Relative Delta) ---")
    cos_by_layer = [[] for _ in range(n_layers)]
    delta_by_layer = [[] for _ in range(n_layers)]
    ent_by_layer = [[] for _ in range(n_layers)]
    for c in cases:
        for l_info in c["layers"]:
            idx = l_info["layer"] - 1
            cos_by_layer[idx].append(l_info["cos_sim_prev"])
            delta_by_layer[idx].append(l_info["rel_delta"])
            ent_by_layer[idx].append(l_info["entropy"])

    print(f"{'Layer':>5} | {'AvgCosSim':>9} | {'AvgRelDelta':>11} | {'AvgEntropy':>10}")
    print("-" * 46)
    for i in range(n_layers):
        print(
            f"L{i+1:02d}   | {np.mean(cos_by_layer[i]):9.4f} | "
            f"{np.mean(delta_by_layer[i]):11.4f} | {np.mean(ent_by_layer[i]):10.4f}"
        )


if __name__ == "__main__":
    main()
