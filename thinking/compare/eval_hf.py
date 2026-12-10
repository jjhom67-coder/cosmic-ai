#!/usr/bin/env python3
"""
Ask a HuggingFace model (full precision, transformers) the 24 everyday questions and the 33
held-out problems under the same conditions as the other models: same system prompt, the plain
question, greedy decoding, thinking mode off.

Usage:
  python thinking/compare/eval_hf.py Qwen/Qwen3.5-0.8B --tag qwen35_08b [--max-tokens 512]
Writes thinking/compare/results/eval_<tag>.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "train"))
from tasks import check  # noqa: E402

SYSTEM = "你是一個樂於助人的助手。"


def load(model_id):
    try:
        return AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
    except (ValueError, KeyError):
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.float32)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = load(args.model).eval()
    print(type(model).__name__, f"{sum(p.numel() for p in model.parameters()) / 1e6:.0f}M params", flush=True)

    heldout = [json.loads(l) for l in open(HERE.parent / "train" / "heldout.jsonl", encoding="utf-8")]
    everyday = json.loads((HERE.parent / "everyday_questions.json").read_text(encoding="utf-8"))
    items = [("heldout", p) for p in heldout] + [("everyday", q) for q in everyday]

    rows, t_all = [], time.time()
    for n, (kind, item) in enumerate(items, 1):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": item["q"]}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok(text, return_tensors="pt")
        t0 = time.time()
        out = model.generate(**ids, max_new_tokens=args.max_tokens, do_sample=False, repetition_penalty=1.0,
                             temperature=None, top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
        new = out[0][ids["input_ids"].shape[-1]:]
        reply = tok.decode(new, skip_special_tokens=True).strip()
        row = {"set": kind, "id": item["id"], "q": item["q"], "reply": reply, "tokens": int(new.shape[-1]),
               "seconds": round(time.time() - t0, 1), "cut_off": int(new.shape[-1]) >= args.max_tokens}
        if kind == "heldout":
            row["kind"] = item["kind"]
            row["ok"] = check(item["answer"], reply)
        rows.append(row)
        print(f"[{n}/{len(items)}] {item['id']:22s} {row['tokens']:4d} tok {row['seconds']:5.1f}s "
              f"{'ok' if row.get('ok') else ('--' if kind == 'everyday' else 'x')}", flush=True)

    held = [r for r in rows if r["set"] == "heldout"]
    by = {}
    for r in held:
        by.setdefault(r["kind"], []).append(r["ok"])
    result = {"model": args.model, "tag": args.tag, "max_tokens": args.max_tokens,
              "heldout_correct": sum(r["ok"] for r in held), "heldout_total": len(held),
              "by_kind": {k: f"{sum(v)}/{len(v)}" for k, v in by.items()},
              "over_200_tokens": sum(r["tokens"] > 200 for r in rows), "cut_off": sum(r["cut_off"] for r in rows),
              "seconds": round(time.time() - t_all, 1), "rows": rows}
    path = HERE / "results" / f"eval_{args.tag}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"held-out {result['heldout_correct']}/{result['heldout_total']} {result['by_kind']} | over 200 tokens: "
          f"{result['over_200_tokens']} | cut off: {result['cut_off']} | {result['seconds']}s -> {path}")


if __name__ == "__main__":
    main()
