#!/usr/bin/env python3
"""
Ask a GGUF model (run with llama.cpp) the 24 everyday questions and the 33 held-out problems
under the same conditions as the Qwen2.5-0.5B baseline: same system prompt, the plain question,
greedy decoding, thinking mode left off.

Usage:
  python thinking/compare/eval_gguf.py MODEL.gguf --tag gemma4_e2b_q4 [--max-tokens 512]
Writes thinking/compare/results/eval_<tag>.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

from llama_cpp import Llama

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "train"))
from tasks import check  # noqa: E402

SYSTEM = "你是一個樂於助人的助手。"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    llm = Llama(model_path=args.model, n_ctx=4096, n_threads=args.threads, verbose=False)
    heldout = [json.loads(l) for l in open(HERE.parent / "train" / "heldout.jsonl", encoding="utf-8")]
    everyday = json.loads((HERE.parent / "everyday_questions.json").read_text(encoding="utf-8"))
    items = [("heldout", p) for p in heldout] + [("everyday", q) for q in everyday]

    rows, t_all = [], time.time()
    for n, (kind, item) in enumerate(items, 1):
        t0 = time.time()
        out = llm.create_chat_completion(
            messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": item["q"]}],
            temperature=0.0, top_k=1, max_tokens=args.max_tokens)
        reply = out["choices"][0]["message"]["content"].strip()
        row = {"set": kind, "id": item["id"], "q": item["q"], "reply": reply,
               "tokens": out["usage"]["completion_tokens"], "seconds": round(time.time() - t0, 1),
               "cut_off": out["choices"][0]["finish_reason"] == "length"}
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
    out = {"model": Path(args.model).name, "tag": args.tag, "max_tokens": args.max_tokens,
           "heldout_correct": sum(r["ok"] for r in held), "heldout_total": len(held),
           "by_kind": {k: f"{sum(v)}/{len(v)}" for k, v in by.items()},
           "over_200_tokens": sum(r["tokens"] > 200 for r in rows), "cut_off": sum(r["cut_off"] for r in rows),
           "seconds": round(time.time() - t_all, 1), "rows": rows}
    path = HERE / "results" / f"eval_{args.tag}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"held-out {out['heldout_correct']}/{out['heldout_total']} {out['by_kind']} | over 200 tokens: "
          f"{out['over_200_tokens']} | cut off: {out['cut_off']} | {out['seconds']}s -> {path}")


if __name__ == "__main__":
    main()
