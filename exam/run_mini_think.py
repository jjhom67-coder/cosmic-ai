#!/usr/bin/env python3
"""
Trick 2 ("想清楚再答") and Trick 3 ("多想幾遍投票"), optionally stacked on Trick 1 ("查筆記").

  --think        ask for short step-by-step reasoning, then a last line "答案：..."; the reply is
                 started for the model with "讓我們一步一步想：" so it cannot skip the reasoning
  --votes K      sample K answers (Qwen's default sampling: T=0.7, top_p=0.8, top_k=20)
                 and keep the most common final answer; agreement = winner votes / K
  --notes        Trick 1 with agy's retriever (exam/run_mini_notes.py), two fixes from Round 5:
                 only the top-1 note is shown, and questions that open no note keep the
                 baseline system prompt (the notes instruction is only added when notes are shown)

Final-answer extraction (part of the technique, not of the scorer): the text after the last
"答案：" if present, otherwise the last non-empty line. Votes compare extracted answers by their
first number when they have one, otherwise by normalized text. Never reads answer_key_v1.jsonl.

Usage:
  python exam/run_mini_think.py --tag qwen05b_think --think
  python exam/run_mini_think.py --tag qwen05b_think_vote5 --think --votes 5
  python exam/run_mini_think.py --tag qwen05b_notes1_think_vote5 --notes --think --votes 5
Writes exam/answers/mini_<tag>_v1.jsonl and exam/results/mini_<tag>_v1.json
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_mini_baseline import SYSTEM_PROMPT  # noqa: E402
from run_mini_notes import SimpleNoteRetriever  # noqa: E402
from scorer import final_segment, first_number, load_jsonl, normalize, print_report, score_file  # noqa: E402

NOTES_SYSTEM_PROMPT = SYSTEM_PROMPT + "回答時以下方的參考筆記為準。"
THINK_SUFFIX = "\n\n請先一步一步簡短地想清楚，最後一行寫「答案：」加上題目要求的最終答案。"
THINK_PREFILL = "讓我們一步一步想：\n"


def chat_text(tokenizer, system, user):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def extract_final(text: str) -> str:
    if "答案:" in text or "答案：" in text:
        return final_segment(text).strip()
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def vote_key(final: str):
    num = first_number(final)
    return ("num", round(num, 6)) if num is not None else ("text", normalize(final)[:40])


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--votes", type=int, default=1)
    parser.add_argument("--notes", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.18)
    parser.add_argument("--only", default="", help="comma-separated question ids, for quick tests")
    args = parser.parse_args()

    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, device_map="cpu")
    model.eval()
    retriever = SimpleNoteRetriever(load_jsonl(HERE / "notes_kb_v1.jsonl")) if args.notes else None

    questions = load_jsonl(HERE / "questions_v1.jsonl")
    if args.only:
        wanted = set(args.only.split(","))
        questions = [q for q in questions if q["id"] in wanted]
    answers_path = HERE / "answers" / f"mini_{args.tag}_v1.jsonl"
    results_path = HERE / "results" / f"mini_{args.tag}_v1.json"
    max_new = 256 if args.think else 64

    t_start = time.perf_counter()
    notes_used = 0
    with open(answers_path, "w", encoding="utf-8") as f:
        for q in questions:
            system, user, note_ids = SYSTEM_PROMPT, q["question"], []
            if retriever is not None:
                hits = retriever.search(q["question"], top_k=1)
                if hits and hits[0][0] >= args.threshold:
                    note = hits[0][1]
                    note_ids = [note["note_id"]]
                    system = NOTES_SYSTEM_PROMPT
                    user = f"【參考筆記】{note['text']}\n\n題目：{q['question']}"
                    notes_used += 1
            if args.think:
                user += THINK_SUFFIX

            prompt = chat_text(tokenizer, system, user) + (THINK_PREFILL if args.think else "")
            inputs = tokenizer(prompt, return_tensors="pt")
            gen = dict(max_new_tokens=max_new, repetition_penalty=1.0, pad_token_id=tokenizer.eos_token_id)
            if args.votes > 1:
                gen.update(do_sample=True, temperature=0.7, top_p=0.8, top_k=20, num_return_sequences=args.votes)
            else:
                gen.update(do_sample=False, temperature=None, top_p=None, top_k=None)
            t0 = time.perf_counter()
            ids = model.generate(**inputs, **gen)
            n_in = inputs["input_ids"].shape[-1]
            samples = [tokenizer.decode(s[n_in:], skip_special_tokens=True).strip() for s in ids]
            finals = [extract_final(s) for s in samples]
            keys = [vote_key(x) for x in finals]
            winner, votes = Counter(keys).most_common(1)[0]
            chosen = finals[keys.index(winner)]
            ms = round((time.perf_counter() - t0) * 1000)

            record = {"id": q["id"], "answer": "答案：" + chosen, "ms": ms,
                      "agreement": round(votes / len(keys), 2), "note_ids": note_ids}
            if args.think or args.votes > 1:
                record["samples"] = samples
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{q['id']}] {ms:6d}ms  agree={record['agreement']:.2f}  {chosen[:40]!r}", flush=True)

    report = score_file(answers_path)
    report["model"] = args.model
    report["technique"] = {"think": args.think, "votes": args.votes, "notes_top1": args.notes}
    report["settings"] = {"max_new_tokens": max_new, "repetition_penalty": 1.0,
                          "sampling": "T=0.7, top_p=0.8, top_k=20" if args.votes > 1 else "greedy",
                          "notes_threshold": args.threshold if args.notes else None,
                          "notes_used_questions": notes_used if args.notes else None}
    report["total_seconds"] = round(time.perf_counter() - t_start, 1)
    results_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print()
    print_report(report)
    print(f"\n共花 {report['total_seconds']} 秒，結果存到 {results_path}")


if __name__ == "__main__":
    main()
