#!/usr/bin/env python3
"""
Empirical test of Tier-1 Vertical Integration (On-Demand KB Injection):
Takes cases from results_qwen05b.json where the mini model failed or needed KB,
injects the retrieved external KB snippet into the mini model's context, and
verifies whether the mini model now matches the Smart Large Model's answer
(and how its confidence/entropy & convergence layer improve).
"""

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from vertical_router_prototype import lookup_kb
from compare_and_analyze import format_chat, check_correctness


@torch.no_grad()
def main():
    res_path = Path("/home/antigravity/brain_ai_lab/results_qwen05b.json")
    data = json.loads(res_path.read_text(encoding="utf-8"))
    model_id = data["model_id"]

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, device_map="cpu")
    model.eval()

    print("=== On-Demand KB Injection Verification ===\n")
    kb_results = []
    for c in data["cases"]:
        kb_hit = lookup_kb(c["prompt"])
        if kb_hit is None:
            continue
        key, fact = kb_hit
        augmented_prompt = f"參考知識：{fact}\n\n根據上述知識回答：{c['prompt']}"
        chat_text = format_chat(tokenizer, augmented_prompt)
        inputs = tokenizer(chat_text, return_tensors="pt")

        t0 = time.perf_counter()
        out = model(**inputs, use_cache=False)
        logits = out.logits[0, -1, :].float()
        probs = F.softmax(logits, dim=-1)
        top_p, _ = torch.max(probs, dim=-1)
        ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum().item()

        gen_ids = model.generate(
            **inputs,
            max_new_tokens=24,
            do_sample=False,
            repetition_penalty=1.0,
            pad_token_id=tokenizer.eos_token_id,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        gen_text = tokenizer.decode(gen_ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
        verdict = check_correctness(c, gen_text)

        kb_results.append({
            "id": c["id"],
            "before_output": c["mini_output"],
            "before_verdict": c["mini_verdict"],
            "before_entropy": c["final_entropy"],
            "after_output": gen_text,
            "after_verdict": verdict,
            "after_entropy": round(ent, 4),
            "after_top1_prob": round(top_p.item(), 4),
            "total_ms": round(total_ms, 1),
        })
        print(
            f"[{c['id']}] Before: {c['mini_verdict']:6s} ({c['mini_output']!r}, H={c['final_entropy']:.2f}) "
            f"--> After KB: {verdict:7s} ({gen_text!r}, H={ent:.2f}, P1={top_p.item():.3f}, {total_ms:.0f}ms)"
        )

    out_path = Path("/home/antigravity/brain_ai_lab/results_kb_injection.json")
    out_path.write_text(json.dumps(kb_results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved KB injection results to {out_path}")


if __name__ == "__main__":
    main()
