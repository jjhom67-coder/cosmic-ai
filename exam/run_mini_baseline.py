#!/usr/bin/env python3
"""
Mini model, no techniques ("裸考"): answer all exam v1 questions once and score them.

Settings: greedy decoding, repetition_penalty=1.0, max 64 new tokens, same system prompt as Round 1.

Usage:
  python exam/run_mini_baseline.py [--model Qwen/Qwen2.5-0.5B-Instruct] [--tag qwen05b_baseline]
Writes:
  exam/answers/mini_<tag>_v1.jsonl
  exam/results/mini_<tag>_v1.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from scorer import load_jsonl, print_report, score_file  # noqa: E402

SYSTEM_PROMPT = "你是一個簡潔精準的助手，請直接回答問題。"


def chat_text(tokenizer, question):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--tag", default="qwen05b_baseline")
    args = parser.parse_args()

    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, device_map="cpu")
    model.eval()

    answers_path = HERE / "answers" / f"mini_{args.tag}_v1.jsonl"
    results_path = HERE / "results" / f"mini_{args.tag}_v1.json"
    answers_path.parent.mkdir(exist_ok=True)
    results_path.parent.mkdir(exist_ok=True)

    questions = load_jsonl(HERE / "questions_v1.jsonl")
    t_start = time.perf_counter()
    with open(answers_path, "w", encoding="utf-8") as f:
        for q in questions:
            inputs = tokenizer(chat_text(tokenizer, q["question"]), return_tensors="pt")
            t0 = time.perf_counter()
            ids = model.generate(
                **inputs, max_new_tokens=64, do_sample=False, repetition_penalty=1.0,
                temperature=None, top_p=None, top_k=None, pad_token_id=tokenizer.eos_token_id,
            )
            answer = tokenizer.decode(ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
            ms = round((time.perf_counter() - t0) * 1000)
            f.write(json.dumps({"id": q["id"], "answer": answer, "ms": ms}, ensure_ascii=False) + "\n")
            print(f"[{q['id']}] {ms:5d}ms  {answer[:50]!r}")

    report = score_file(answers_path)
    report["model"] = args.model
    report["settings"] = {"decoding": "greedy", "repetition_penalty": 1.0, "max_new_tokens": 64,
                          "system_prompt": SYSTEM_PROMPT}
    report["total_seconds"] = round(time.perf_counter() - t_start, 1)
    results_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print()
    print_report(report)
    print(f"\n共花 {report['total_seconds']} 秒，結果存到 {results_path}")


if __name__ == "__main__":
    main()
