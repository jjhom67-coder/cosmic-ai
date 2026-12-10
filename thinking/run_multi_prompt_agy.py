#!/usr/bin/env python3
"""
Multi-Prompt Common Thinking Path Experiment on Qwen2.5-0.5B-Instruct (agy)
---------------------------------------------------------------------------
Asks the SAME tiny model (Qwen2.5-0.5B-Instruct) the SAME 24 everyday questions
from thinking/everyday_questions.json under 3 DIFFERENT prompts:
  P1_direct : 直覺生活問答（直接說想法並給答案）
  P2_teach  : 教小朋友白話（用最簡單白話說清楚為什麼，再給結論）
  P3_check  : 抓重點加檢查（先抓關鍵條件，算完/選完檢查合不合理，再給結論）

Does NOT penalize answering early. Records all 72 raw responses so we can:
  1. Compare which questions are answered CORRECTLY across prompts and extract
     the common underlying thinking patterns of CORRECT answers.
  2. Separate NEAR-MISS errors (close to right, off by 1 step) from FAR-WRONG errors.
  3. Plot visual comparisons for the founder.

Usage:
  python thinking/run_multi_prompt_agy.py
Writes:
  thinking/results/multi_prompt_qwen05b.json
"""

import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent

PROMPTS = {
    "P1_direct": {
        "label": "提示A：直接生活問答",
        "system": "你是一個生活小幫手，請簡短說出你的想法並給出答案。",
    },
    "P2_teach": {
        "label": "提示B：教小朋友講理由",
        "system": "請用最簡單的白話，像教小朋友一樣講清楚為什麼這樣算或這樣選，最後給出結論。",
    },
    "P3_check": {
        "label": "提示C：抓條件再檢查",
        "system": "請先抓出題目最關鍵的條件，算完或選完後檢查看看合不合理，最後給出結論。",
    },
}


@torch.no_grad()
def ask(model, tokenizer, system: str, question: str, max_new_tokens: int = 96):
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt")
    t0 = time.perf_counter()
    ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=1.0,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=tokenizer.eos_token_id,
    )
    ms = round((time.perf_counter() - t0) * 1000)
    out = tokenizer.decode(ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
    return out, ms


def main():
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    torch.manual_seed(0)
    questions = json.loads((HERE / "everyday_questions.json").read_text(encoding="utf-8"))
    out_path = HERE / "results" / "multi_prompt_qwen05b.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading {model_id}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, device_map="cpu")
    model.eval()

    t_all = time.perf_counter()
    rows = []
    max_toks = 72
    for q in questions:
        entry = {"id": q["id"], "domain": q["domain"], "q": q["q"], "responses": {}}
        for pkey, pinfo in PROMPTS.items():
            out, ms = ask(model, tokenizer, pinfo["system"], q["q"], max_new_tokens=max_toks)
            entry["responses"][pkey] = {"answer": out, "ms": ms}
        rows.append(entry)
        payload = {
            "model": model_id,
            "prompts": PROMPTS,
            "max_new_tokens": max_toks,
            "total_seconds": round(time.perf_counter() - t_all, 1),
            "items": rows,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[{q['id']}] "
            f"P1={entry['responses']['P1_direct']['answer'][:22]!r} | "
            f"P2={entry['responses']['P2_teach']['answer'][:22]!r} | "
            f"P3={entry['responses']['P3_check']['answer'][:22]!r}",
            flush=True,
        )

    print(f"\nDone {len(rows)}/24 in {round(time.perf_counter() - t_all, 1)}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
