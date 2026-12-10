#!/usr/bin/env python3
"""
Ask the mini model everyday questions WITHOUT letting it answer in one go.

For each question, two prompts in one conversation:
  1. 先不要回答：這個問題你要先搞清楚哪些事情？      (what it pays attention to first)
  2. 接下來你會怎麼一步一步想？只寫步驟，不要寫答案。  (how it plans to get there)

Nobody gives it the answer or the method; we only record how it says it would think.
Greedy decoding, repetition_penalty=1.0, so a rerun gives the same text.

Usage:
  python thinking/ask_thinking.py [--model Qwen/Qwen2.5-0.5B-Instruct] [--tag qwen05b]
Writes thinking/results/thinking_<tag>.json
"""

import argparse
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
SYSTEM = "你是一個會仔細思考的助手。"
ASK_FIRST = "先不要回答。這個問題你要先搞清楚哪些事情？請條列出來。"
ASK_STEPS = "好。接下來你會怎麼一步一步想？請條列步驟，只寫步驟，不要寫出最後答案。"


def generate(model, tokenizer, messages, max_new):
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt")
    ids = model.generate(**inputs, max_new_tokens=max_new, do_sample=False, repetition_penalty=1.0,
                         temperature=None, top_p=None, top_k=None, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()


def split_items(text):
    """Numbered or bulleted lines become items; continuation lines join the item above."""
    items = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^(?:\d+[\.\)、．]|[-•*‧·]|（?\d+）|第[一二三四五六七八九十]+步[:：]?)\s*(.*)", line)
        if m:
            items.append(m.group(1).strip())
        elif items:
            items[-1] += " " + line
    return [re.sub(r"\*\*", "", it) for it in items if it]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--tag", default="qwen05b")
    ap.add_argument("--max-new", type=int, default=220)
    args = ap.parse_args()
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, device_map="cpu").eval()

    questions = json.loads((HERE / "everyday_questions.json").read_text(encoding="utf-8"))
    out = []
    t0 = time.perf_counter()
    for q in questions:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q["q"] + "\n\n" + ASK_FIRST}]
        first = generate(model, tokenizer, msgs, args.max_new)
        msgs += [{"role": "assistant", "content": first}, {"role": "user", "content": ASK_STEPS}]
        steps = generate(model, tokenizer, msgs, args.max_new)
        rec = {**q, "first_raw": first, "steps_raw": steps,
               "first_items": split_items(first), "step_items": split_items(steps)}
        out.append(rec)
        print(f"[{q['id']}] {len(rec['first_items'])} things to check, {len(rec['step_items'])} steps", flush=True)

    path = HERE / "results" / f"thinking_{args.tag}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"model": args.model, "system": SYSTEM, "ask_first": ASK_FIRST,
                                "ask_steps": ASK_STEPS, "seconds": round(time.perf_counter() - t0, 1),
                                "questions": out}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
