#!/usr/bin/env python3
"""
Ask the same 24 everyday questions with six different hints about HOW to think.
No hint contains an answer, a formula or a worked example.

  direct    the question alone
  steps     think step by step, end with 答案：
  real      imagine it really happens to you and what you would actually do
  givens    first list what is given and what is asked
  check     answer, then check whether it makes sense and fix it
  expert    system prompt: an experienced, careful person

Greedy decoding, repetition_penalty=1.0 (a rerun gives the same text).

Usage:
  python thinking/ask_variants.py [--model Qwen/Qwen2.5-0.5B-Instruct] [--tag qwen05b]
Writes thinking/results/variants_<tag>.json
"""

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
BASE_SYSTEM = "你是一個樂於助人的助手。"
END = "最後一行寫「答案：」加上你的答案。"
VARIANTS = {
    "direct": (BASE_SYSTEM, "{q}"),
    "steps": (BASE_SYSTEM, "{q}\n\n請一步一步想。" + END),
    "real": (BASE_SYSTEM, "{q}\n\n回答前，先想像這件事真的發生在你身上，實際上會怎麼做，再回答。" + END),
    "givens": (BASE_SYSTEM, "{q}\n\n先列出題目給了哪些條件、要求的是什麼，再回答。" + END),
    "check": (BASE_SYSTEM, "{q}\n\n先回答，然後檢查你的答案合不合理，不合理就修正。最後一行寫「最後答案：」加上你的答案。"),
    "expert": ("你是一位很有生活經驗、做事細心的人。", "{q}\n\n" + END),
}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--tag", default="qwen05b")
    ap.add_argument("--max-new", type=int, default=320)
    args = ap.parse_args()
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, device_map="cpu").eval()
    questions = json.loads((HERE / "everyday_questions.json").read_text(encoding="utf-8"))

    out, t0 = [], time.perf_counter()
    for name, (system, template) in VARIANTS.items():
        for q in questions:
            msgs = [{"role": "system", "content": system}, {"role": "user", "content": template.format(q=q["q"])}]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = tok(text, return_tensors="pt")
            ids = model.generate(**inputs, max_new_tokens=args.max_new, do_sample=False, repetition_penalty=1.0,
                                 temperature=None, top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
            reply = tok.decode(ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
            out.append({"variant": name, "id": q["id"], "domain": q["domain"], "q": q["q"], "reply": reply})
            print(f"[{name}/{q['id']}] {reply[-60:]!r}", flush=True)

    path = HERE / "results" / f"variants_{args.tag}.json"
    path.write_text(json.dumps({"model": args.model, "variants": {k: list(v) for k, v in VARIANTS.items()},
                                "seconds": round(time.perf_counter() - t0, 1), "replies": out},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
