#!/usr/bin/env python3
"""
Trick 1 ("查筆記"): Mini model + real retrieval from an external notebook with distractors.

Design rules (no cheating):
  1. Never reads answer_key_v1.jsonl and never matches by question ID.
  2. Retrieves Top-K notes from exam/notes_kb_v1.jsonl using pure text IDF-weighted
     matching over CJK bigrams + alphanumeric tokens.
  3. Only opens the notebook when top-1 relevance >= threshold (otherwise answers directly).
  4. When opened, feeds Top-3 retrieved notes (shuffled deterministically so the top match
     is not always first), forcing the mini model to filter out related distractors.
  5. Uses the exact same model, greedy decoding, repetition_penalty=1.0, and scorer.py
     as exam/run_mini_baseline.py so scores are apples-to-apples comparable.

Usage:
  python exam/run_mini_notes.py [--model Qwen/Qwen2.5-0.5B-Instruct] [--tag qwen05b_notes]
Writes:
  exam/answers/mini_<tag>_v1.jsonl
  exam/results/mini_<tag>_v1.json
"""

import argparse
import json
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from scorer import load_jsonl, print_report, score_file  # noqa: E402

SYSTEM_PROMPT = (
    "你是一個簡潔精準的助手。如果下方有提供參考筆記，請仔細辨別與問題最相符的那一條筆記，"
    "忽略無關的干擾筆記，並嚴格依照題目要求的格式直接回答問題。"
)

BOILERPLATE_RE = re.compile(
    r"(請直接回答數字|不要解釋|請只回答[^。？?]*|請回答[^。？?]*|請用最短的方式回答|請問|是什麼|是哪一個|是哪一位|是哪一條|是哪一座|是哪一顆|是多少|有幾個|有幾條|有幾名|有幾塊|有幾顆|有幾種|有幾天|有幾層|有幾個月|有幾分鐘)"
)


def extract_terms(text: str) -> List[str]:
    """Extract alphanumeric words/numbers + CJK unigrams & bigrams for bilingual retrieval."""
    cleaned = BOILERPLATE_RE.sub(" ", text).lower()
    terms: List[str] = []
    # Alphanumeric tokens (e.g., 79, 404, python, cpu, au, h2o)
    for tok in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", cleaned):
        terms.append(tok)
    # CJK spans -> bigrams (stronger) + unigrams (fallback)
    for span in re.findall(r"[\u4e00-\u9fff]+", cleaned):
        for i in range(len(span) - 1):
            terms.append("bg:" + span[i : i + 2])
        for ch in span:
            terms.append("ug:" + ch)
    return terms


class SimpleNoteRetriever:
    def __init__(self, notes: List[Dict]):
        self.notes = notes
        self.doc_terms = [Counter(extract_terms(n["text"])) for n in notes]
        n_docs = len(notes)
        df: Counter = Counter()
        for dt in self.doc_terms:
            for t in dt:
                df[t] += 1
        self.idf: Dict[str, float] = {
            t: math.log((n_docs + 1) / (c + 1)) + 1.0 for t, c in df.items()
        }
        self.doc_norms = [self._norm(dt) for dt in self.doc_terms]

    def _weight(self, term: str, count: int) -> float:
        # Give higher weight to alphanumeric tokens and CJK bigrams than single CJK chars
        base = 2.0 if not term.startswith("ug:") else 0.5
        return base * (1.0 + math.log(count)) * self.idf.get(term, 1.0)

    def _norm(self, counter: Counter) -> float:
        return math.sqrt(sum(self._weight(t, c) ** 2 for t, c in counter.items())) + 1e-8

    def search(self, query: str, top_k: int = 3) -> List[Tuple[float, Dict]]:
        q_terms = Counter(extract_terms(query))
        if not q_terms:
            return []
        q_norm = self._norm(q_terms)
        scored = []
        for idx, dt in enumerate(self.doc_terms):
            dot = 0.0
            for t, qc in q_terms.items():
                if t in dt:
                    dot += self._weight(t, qc) * self._weight(t, dt[t])
            if dot > 0:
                score = dot / (q_norm * self.doc_norms[idx])
                scored.append((score, self.notes[idx]))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:top_k]


def build_prompt(question: str, retrieved: List[Dict]) -> str:
    if not retrieved:
        return question
    lines = ["【參考筆記】（其中可能包含與題目無關或容易混淆的干擾筆記，請挑選正確的一條）"]
    for i, n in enumerate(retrieved, 1):
        lines.append(f"{i}. {n['text']}")
    lines.append(f"\n題目：{question}")
    return "\n".join(lines)


def chat_text(tokenizer, user_content: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--tag", default="qwen05b_notes")
    parser.add_argument("--threshold", type=float, default=0.18)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    torch.manual_seed(0)
    rng = random.Random(42)

    notes = load_jsonl(HERE / "notes_kb_v1.jsonl")
    retriever = SimpleNoteRetriever(notes)
    questions = load_jsonl(HERE / "questions_v1.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, device_map="cpu")
    model.eval()

    answers_path = HERE / "answers" / f"mini_{args.tag}_v1.jsonl"
    results_path = HERE / "results" / f"mini_{args.tag}_v1.json"
    answers_path.parent.mkdir(exist_ok=True)
    results_path.parent.mkdir(exist_ok=True)

    kb_used_count = 0
    t_start = time.perf_counter()
    with open(answers_path, "w", encoding="utf-8") as f:
        for q in questions:
            hits = retriever.search(q["question"], top_k=args.top_k)
            top_score = hits[0][0] if hits else 0.0
            if top_score >= args.threshold:
                selected = [n for _, n in hits]
                rng.shuffle(selected)  # don't always put best match first
                kb_used_count += 1
            else:
                selected = []

            user_content = build_prompt(q["question"], selected)
            inputs = tokenizer(chat_text(tokenizer, user_content), return_tensors="pt")
            t0 = time.perf_counter()
            ids = model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False,
                repetition_penalty=1.0,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.eos_token_id,
            )
            answer = tokenizer.decode(ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
            ms = round((time.perf_counter() - t0) * 1000)
            record = {
                "id": q["id"],
                "answer": answer,
                "ms": ms,
                "kb_used": bool(selected),
                "top_score": round(top_score, 4),
                "note_ids": [n["note_id"] for n in selected],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            tag = f"KB({top_score:.2f})" if selected else f"NO({top_score:.2f})"
            print(f"[{q['id']}] {tag:10s} {ms:5d}ms  {answer[:45]!r}")

    report = score_file(answers_path)
    report["model"] = args.model
    report["technique"] = "trick1_notes_retrieval_with_distractors"
    report["settings"] = {
        "decoding": "greedy",
        "repetition_penalty": 1.0,
        "max_new_tokens": 64,
        "kb_file": "exam/notes_kb_v1.jsonl",
        "kb_size": len(notes),
        "top_k": args.top_k,
        "threshold": args.threshold,
        "kb_used_questions": kb_used_count,
    }
    report["total_seconds"] = round(time.perf_counter() - t_start, 1)
    results_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print()
    print_report(report)
    print(f"\n共翻筆記 {kb_used_count}/100 題，耗時 {report['total_seconds']} 秒，結果存到 {results_path}")


if __name__ == "__main__":
    main()
