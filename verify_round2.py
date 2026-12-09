#!/usr/bin/env python3
"""
Round 2 verification (Claude): re-checks the measuring instruments behind Round 1.

Checks:
  1. Does Qwen's default generation_config (repetition_penalty=1.1) change the answers?
  2. Is the Round 1 "final-layer confidence" the model's real output distribution?
     (HF already applies the final RMSNorm to hidden_states[-1]; Round 1 applied it again.)
  3. Honest early-exit layer: earliest layer whose logit-lens top-1 equals the real output
     AND has >= 90% probability, with the final layer read from the real logits.
  4. KB injection with and without repetition penalty.
  5. Parallel-layer test with a control (no pairs -> KL must be ~0) and a dose sweep.
  6. Re-score the stored Round 1 verdicts with the current check_correctness().

Usage:
  python verify_round2.py [--model Qwen/Qwen2.5-0.5B-Instruct] [--output results_round2_verify.json]
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from compare_and_analyze import (
    BENCHMARK_CASES,
    check_correctness,
    format_chat,
    test_parallel_middle_layers,
)
from vertical_router_prototype import lookup_kb

HERE = Path(__file__).resolve().parent


def top_k(tokenizer, probs, k=5):
    p, idx = torch.topk(probs, k)
    return [(tokenizer.decode([i]), round(v, 4)) for v, i in zip(p.tolist(), idx.tolist())]


@torch.no_grad()
def generate(model, tokenizer, inputs, repetition_penalty):
    ids = model.generate(
        **inputs,
        max_new_tokens=32,
        do_sample=False,
        repetition_penalty=repetition_penalty,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()


@torch.no_grad()
def inspect_case(model, tokenizer, case, prompt):
    text = format_chat(tokenizer, prompt)
    inputs = tokenizer(text, return_tensors="pt")
    out = model(**inputs, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states
    n_layers = len(hs) - 1

    real_logits = out.logits[0, -1, :].float()
    real_probs = F.softmax(real_logits, dim=-1)
    real_top1 = int(torch.argmax(real_probs))

    # Round 1 method on the last layer: norm applied to an already-normed vector.
    r1_logits = model.lm_head(model.model.norm(hs[-1][:, -1:, :]))[0, 0, :].float()
    r1_probs = F.softmax(r1_logits, dim=-1)
    # Without the extra norm, the last hidden state reproduces the real logits exactly.
    direct_logits = model.lm_head(hs[-1][:, -1:, :])[0, 0, :].float()

    # Honest logit lens: norm for layers 1..L-1, real logits for layer L.
    first_confident = None
    for layer in range(1, n_layers + 1):
        if layer < n_layers:
            lg = model.lm_head(model.model.norm(hs[layer][:, -1:, :]))[0, 0, :].float()
        else:
            lg = real_logits
        pr = F.softmax(lg, dim=-1)
        top_p, top_i = torch.max(pr, dim=-1)
        if int(top_i) == real_top1 and float(top_p) >= 0.9:
            first_confident = layer
            break

    out_rp11 = generate(model, tokenizer, inputs, 1.1)
    out_rp10 = generate(model, tokenizer, inputs, 1.0)
    return {
        "num_layers": n_layers,
        "real_top5": top_k(tokenizer, real_probs),
        "real_top1_prob": round(float(real_probs[real_top1]), 4),
        "round1_final_top1": tokenizer.decode([int(torch.argmax(r1_probs))]),
        "round1_final_top1_prob": round(float(r1_probs.max()), 4),
        "max_abs_diff_direct_vs_real": float((direct_logits - real_logits).abs().max()),
        "first_layer_top1_matches_and_ge_90pct": first_confident,
        "output_rep_penalty_1.1": out_rp11,
        "verdict_rep_penalty_1.1": check_correctness(case, out_rp11),
        "output_rep_penalty_1.0": out_rp10,
        "verdict_rep_penalty_1.0": check_correctness(case, out_rp10),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--output", default=str(HERE / "results_round2_verify.json"))
    args = parser.parse_args()

    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, device_map="cpu")
    model.eval()
    report = {
        "model_id": args.model,
        "attn_implementation": model.config._attn_implementation,
        "default_repetition_penalty": model.generation_config.repetition_penalty,
    }
    print(f"default repetition_penalty = {report['default_repetition_penalty']}, "
          f"attn = {report['attn_implementation']}\n")

    print("=== 1-3. Plain questions ===")
    plain = []
    for case in BENCHMARK_CASES:
        r = inspect_case(model, tokenizer, case, case["prompt"])
        plain.append({"id": case["id"], **r})
        print(f"[{case['id']}] rp1.1={r['output_rep_penalty_1.1']!r} ({r['verdict_rep_penalty_1.1']}) | "
              f"rp1.0={r['output_rep_penalty_1.0']!r} ({r['verdict_rep_penalty_1.0']}) | "
              f"real top1 p={r['real_top1_prob']} vs Round1 {r['round1_final_top1']!r} p={r['round1_final_top1_prob']} | "
              f"confident@L{r['first_layer_top1_matches_and_ge_90pct']} | "
              f"direct-vs-real diff={r['max_abs_diff_direct_vs_real']:.2e}")
    report["plain"] = plain

    print("\n=== 4. KB injection ===")
    kb = []
    for case in BENCHMARK_CASES:
        hit = lookup_kb(case["prompt"])
        if hit is None:
            continue
        prompt = f"參考知識：{hit[1]}\n\n根據上述知識回答：{case['prompt']}"
        r = inspect_case(model, tokenizer, case, prompt)
        kb.append({"id": case["id"], **r})
        print(f"[{case['id']}] rp1.1={r['output_rep_penalty_1.1']!r} ({r['verdict_rep_penalty_1.1']}) | "
              f"rp1.0={r['output_rep_penalty_1.0']!r} ({r['verdict_rep_penalty_1.0']}) | top5={r['real_top5']}")
    report["kb_injection"] = kb

    print("\n=== 5. Parallel layers: control + dose sweep ===")
    configs = {
        "control_no_pairs": [],
        "1_pair": [(8, 9)],
        "2_pairs": [(8, 9), (10, 11)],
        "4_pairs_round1": [(8, 9), (10, 11), (12, 13), (14, 15)],
    }
    par = {}
    for name, pairs in configs.items():
        rows = []
        for case in BENCHMARK_CASES:
            r = test_parallel_middle_layers(model, tokenizer, format_chat(tokenizer, case["prompt"]), pairs)
            rows.append({"id": case["id"], "kl": r["kl_div"], "same": r["top1_preserved"]})
        same = sum(x["same"] for x in rows)
        mean_kl = sum(x["kl"] for x in rows) / len(rows)
        par[name] = {"top1_preserved": f"{same}/{len(rows)}", "mean_kl": round(mean_kl, 4), "cases": rows}
        print(f"{name:16s} top1 preserved {same}/{len(rows)}  mean KL {mean_kl:.4f}")
    report["parallel"] = par

    print("\n=== 6. Re-score stored Round 1 verdicts ===")
    stored = json.loads((HERE / "results_qwen05b.json").read_text(encoding="utf-8"))
    rescore = []
    for c in stored["cases"]:
        now = check_correctness(c, c["mini_output"])
        rescore.append({"id": c["id"], "output": c["mini_output"], "stored": c["mini_verdict"], "rescored": now})
        flag = "  <-- MISMATCH" if now != c["mini_verdict"] else ""
        print(f"[{c['id']}] {c['mini_output']!r}: stored={c['mini_verdict']} rescored={now}{flag}")
    report["rescore_round1"] = rescore

    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
