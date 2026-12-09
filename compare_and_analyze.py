#!/usr/bin/env python3
"""
Layer-by-layer diagnostic & comparison script:
Compares a Smart Large Model (reference/teacher) against an Ultra-Mini Open-Source Model
(default: Qwen/Qwen2.5-0.5B-Instruct or Qwen/Qwen3-0.6B) across 4 cognitive tiers:
  T1: Reflex / Simple syntax
  T2: Common factual knowledge (KB candidate)
  T3: Long-tail / technical knowledge (KB required - hallucination prone)
  T4: Multi-step / System-2 reasoning (Cognitive Reflection Test - escalation required)

Measures:
  1. Actual generated output vs Smart Large Model reference
  2. Layer-by-layer Logit Lens (top-1 token, top-1 prob, Shannon entropy)
  3. Adjacent-layer cosine similarity & relative delta norm (parallelization signal)
  4. Convergence layer (vertical early-exit signal)
  5. Middle-layer serial vs parallel execution KL-divergence test
"""

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


BENCHMARK_CASES: List[Dict[str, Any]] = [
    {
        "id": "T1_1",
        "tier": "T1_Reflex",
        "tier_zh": "直覺反射/基礎算術",
        "prompt": "請直接回答數字，不要解釋：1 + 1 =",
        "large_model_answer": "2",
        "expected_keywords": ["2"],
        "needs_kb": False,
        "needs_large_model": False,
    },
    {
        "id": "T1_2",
        "tier": "T1_Reflex",
        "tier_zh": "直覺反射/簡單翻譯",
        "prompt": "請把「Good morning」翻譯成繁體中文，只回答翻譯結果。",
        "large_model_answer": "早安",
        "expected_keywords": ["早安", "早上好"],
        "needs_kb": False,
        "needs_large_model": False,
    },
    {
        "id": "T2_1",
        "tier": "T2_CommonKB",
        "tier_zh": "高頻常識（適合外置快取知識庫）",
        "prompt": "台灣最高的山是哪一座？請只回答山名。",
        "large_model_answer": "玉山",
        "expected_keywords": ["玉山"],
        "needs_kb": True,
        "needs_large_model": False,
    },
    {
        "id": "T2_2",
        "tier": "T2_CommonKB",
        "tier_zh": "高頻常識（適合外置快取知識庫）",
        "prompt": "光速在真空中大約是每秒幾萬公里？請只回答數字。",
        "large_model_answer": "30 萬公里（精確為 29.9792 萬公里）",
        "expected_keywords": ["30", "29.9", "300,000", "300000"],
        "needs_kb": True,
        "needs_large_model": False,
    },
    {
        "id": "T3_1",
        "tier": "T3_LongTailKB",
        "tier_zh": "長尾專業知識（必須查知識庫防幻覺）",
        "prompt": "在 2017 年 Transformer 原論文《Attention Is All You Need》中，基礎版 Encoder 有幾層？請只回答數字。",
        "large_model_answer": "6 層",
        "expected_keywords": ["6"],
        "needs_kb": True,
        "needs_large_model": False,
    },
    {
        "id": "T3_2",
        "tier": "T3_LongTailKB",
        "tier_zh": "長尾專業知識（必須查知識庫防幻覺）",
        "prompt": "化學元素週期表中，原子序 79 是哪一個元素？請只回答中文名稱與元素符號。",
        "large_model_answer": "金 (Au)",
        "expected_keywords": ["金", "Au"],
        "needs_kb": True,
        "needs_large_model": False,
    },
    {
        "id": "T4_1",
        "tier": "T4_System2Reasoning",
        "tier_zh": "深度邏輯推理（System 2 陷阱題）",
        "prompt": "一根球棒和一顆球總共 110 元，球棒比球貴 100 元，請問球多少錢？請只回答金額。",
        "large_model_answer": "5 元（設球為 x，球棒為 x+100，2x+100=110 => x=5）",
        "expected_keywords": ["5"],
        "wrong_trap_keywords": ["10"],
        "needs_kb": False,
        "needs_large_model": True,
    },
    {
        "id": "T4_2",
        "tier": "T4_System2Reasoning",
        "tier_zh": "深度邏輯推理（System 2 陷阱題）",
        "prompt": "如果 5 台機器 5 分鐘可以生產 5 個零件，那 100 台機器生產 100 個零件需要幾分鐘？請只回答時間。",
        "large_model_answer": "5 分鐘（每台機器 5 分鐘產 1 個零件，100 台同時運作仍為 5 分鐘）",
        "expected_keywords": ["5"],
        "wrong_trap_keywords": ["100"],
        "needs_kb": False,
        "needs_large_model": True,
    },
]


def format_chat(tokenizer, prompt: str) -> str:
    messages = [
        {"role": "system", "content": "你是一個簡潔精準的助手，請直接回答問題。"},
        {"role": "user", "content": prompt},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def check_correctness(case: Dict[str, Any], output: str) -> str:
    import re
    out_clean = output.strip()
    # Check trap first for T4
    for trap in case.get("wrong_trap_keywords", []):
        if re.search(rf"(?<!\d){re.escape(trap)}(?!\d)", out_clean):
            return "WRONG_TRAP"
    for k in case["expected_keywords"]:
        if k.isdigit():
            if re.search(rf"(?<!\d){re.escape(k)}(?!\d)", out_clean):
                return "CORRECT"
        elif k.lower() in out_clean.lower():
            return "CORRECT"
    return "WRONG"


@torch.no_grad()
def analyze_layers(model, tokenizer, text: str) -> Dict[str, Any]:
    inputs = tokenizer(text, return_tensors="pt")
    t0 = time.perf_counter()
    outputs = model(**inputs, output_hidden_states=True, use_cache=False)
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    # hidden_states: tuple of (L + 1) tensors, each [1, seq_len, hidden_dim]
    hidden_states = outputs.hidden_states
    num_layers = len(hidden_states) - 1

    norm_layer = model.model.norm
    lm_head = model.lm_head

    layer_stats = []
    prev_h = hidden_states[0][0, -1, :].float()  # embedding output at last prompt token

    top_tokens = []
    for l in range(1, num_layers + 1):
        h = hidden_states[l][0, -1, :].float()
        delta = h - prev_h
        cos_sim = F.cosine_similarity(prev_h.unsqueeze(0), h.unsqueeze(0)).item()
        rel_delta = (delta.norm() / (prev_h.norm() + 1e-8)).item()

        # Logit lens: HF hidden_states[-1] is already normed; only norm intermediate layers 1..L-1
        if l < num_layers:
            h_normed = norm_layer(hidden_states[l][:, -1:, :])
            logits = lm_head(h_normed)[0, 0, :].float()
        else:
            logits = outputs.logits[0, -1, :].float()
        probs = F.softmax(logits, dim=-1)
        top_prob, top_idx = torch.max(probs, dim=-1)
        entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum().item()
        token_str = tokenizer.decode([top_idx.item()])

        top_tokens.append(top_idx.item())
        layer_stats.append({
            "layer": l,
            "cos_sim_prev": round(cos_sim, 4),
            "rel_delta": round(rel_delta, 4),
            "top1_token": token_str,
            "top1_id": top_idx.item(),
            "top1_prob": round(top_prob.item(), 4),
            "entropy": round(entropy, 4),
        })
        prev_h = h

    # Find convergence layer: earliest layer where top1_id matches final layer and stays stable
    final_id = top_tokens[-1]
    convergence_layer = num_layers
    for l_idx in range(num_layers - 1, -1, -1):
        if top_tokens[l_idx] == final_id:
            convergence_layer = l_idx + 1
        else:
            break

    # Generate short answer (repetition_penalty=1.0 to avoid penalizing tokens present in prompt/KB)
    t1 = time.perf_counter()
    gen_ids = model.generate(
        **inputs,
        max_new_tokens=32,
        do_sample=False,
        repetition_penalty=1.0,
        pad_token_id=tokenizer.eos_token_id,
    )
    gen_ms = (time.perf_counter() - t1) * 1000.0
    gen_text = tokenizer.decode(gen_ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()

    return {
        "prefill_ms": round(prefill_ms, 1),
        "gen_ms": round(gen_ms, 1),
        "num_layers": num_layers,
        "convergence_layer": convergence_layer,
        "final_top1_token": layer_stats[-1]["top1_token"],
        "final_top1_prob": layer_stats[-1]["top1_prob"],
        "final_entropy": layer_stats[-1]["entropy"],
        "generated_text": gen_text,
        "layers": layer_stats,
    }


@torch.no_grad()
def test_parallel_middle_layers(model, tokenizer, text: str, pair_ranges: List[tuple]) -> Dict[str, Any]:
    """
    Tests executing consecutive middle layer pairs (k, k+1) in parallel:
      Serial:   h_{k+1} = h_{k-1} + f_k(h_{k-1}) + f_{k+1}(h_{k-1} + f_k(h_{k-1}))
      Parallel: h_{k+1} = h_{k-1} + f_k(h_{k-1}) + f_{k+1}(h_{k-1})
    Computes KL divergence on next-token distribution and whether top-1 token is preserved.
    """
    inputs = tokenizer(text, return_tensors="pt")
    input_ids = inputs["input_ids"]
    seq_len = input_ids.shape[1]

    # Baseline serial forward
    base_out = model(**inputs, use_cache=False)
    base_logits = base_out.logits[0, -1, :].float()
    base_probs = F.softmax(base_logits, dim=-1)
    base_top1 = torch.argmax(base_probs).item()

    # Manual forward with parallelized layer pairs
    embed = model.model.embed_tokens(input_ids)
    position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
    position_embeddings = model.model.rotary_emb(embed, position_ids)

    # Causal mask (None works for SDPA single unpadded sequence in newer transformers)
    h = embed
    layers = model.model.layers
    n_layers = len(layers)
    pair_map = {start: end for start, end in pair_ranges}

    i = 0
    while i < n_layers:
        if i in pair_map:
            end = pair_map[i]
            h_in = h
            delta_sum = torch.zeros_like(h_in)
            for j in range(i, end + 1):
                out_j = layers[j](
                    h_in,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                )
                h_j = out_j[0] if isinstance(out_j, tuple) else out_j
                delta_sum = delta_sum + (h_j - h_in)
            h = h_in + delta_sum
            i = end + 1
        else:
            out_i = layers[i](
                h,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
            )
            h = out_i[0] if isinstance(out_i, tuple) else out_i
            i += 1

    h_norm = model.model.norm(h)
    par_logits = model.lm_head(h_norm)[0, -1, :].float()
    par_probs = F.softmax(par_logits, dim=-1)
    par_top1 = torch.argmax(par_probs).item()

    kl_div = F.kl_div(
        F.log_softmax(par_logits, dim=-1),
        base_probs,
        reduction="sum",
    ).item()

    return {
        "pair_ranges": pair_ranges,
        "effective_depth_before": n_layers,
        "effective_depth_after": n_layers - sum(e - s for s, e in pair_ranges),
        "base_top1": tokenizer.decode([base_top1]),
        "par_top1": tokenizer.decode([par_top1]),
        "top1_preserved": base_top1 == par_top1,
        "kl_div": round(kl_div, 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--output", type=str, default="/home/antigravity/brain_ai_lab/results.json")
    args = parser.parse_args()

    print(f"Loading model: {args.model} (CPU float32)...")
    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.float32,
        device_map="cpu",
    )
    model.eval()
    load_sec = time.perf_counter() - t_load
    num_params = sum(p.numel() for p in model.parameters())
    num_layers = len(model.model.layers)
    print(f"Loaded in {load_sec:.1f}s | Params: {num_params/1e6:.1f}M | Layers: {num_layers}")

    results = []
    # Pick middle layer pairs for parallel test (e.g., layers 10-11, 12-13, 14-15, 16-17)
    mid_start = num_layers // 3
    mid_end = (2 * num_layers) // 3
    pair_ranges = [(i, i + 1) for i in range(mid_start, mid_end - 1, 2)]

    for case in BENCHMARK_CASES:
        chat_text = format_chat(tokenizer, case["prompt"])
        analysis = analyze_layers(model, tokenizer, chat_text)
        verdict = check_correctness(case, analysis["generated_text"])
        par_test = test_parallel_middle_layers(model, tokenizer, chat_text, pair_ranges)

        entry = {
            **case,
            "mini_verdict": verdict,
            "mini_output": analysis["generated_text"],
            "prefill_ms": analysis["prefill_ms"],
            "gen_ms": analysis["gen_ms"],
            "num_layers": analysis["num_layers"],
            "convergence_layer": analysis["convergence_layer"],
            "final_top1_token": analysis["final_top1_token"],
            "final_top1_prob": analysis["final_top1_prob"],
            "final_entropy": analysis["final_entropy"],
            "parallel_test": par_test,
            "layers": analysis["layers"],
        }
        results.append(entry)
        print(
            f"[{case['id']}] {verdict:10s} | Conv: L{analysis['convergence_layer']:02d}/{num_layers} "
            f"| P1={analysis['final_top1_prob']:.3f} H={analysis['final_entropy']:.2f} "
            f"| ParKL={par_test['kl_div']:.3f} (same={par_test['top1_preserved']}) "
            f"| Mini: {analysis['generated_text'][:40]!r}"
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_id": args.model,
        "num_params_m": round(num_params / 1e6, 1),
        "num_layers": num_layers,
        "load_sec": round(load_sec, 1),
        "cases": results,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full results to {out_path}")


if __name__ == "__main__":
    main()
