#!/usr/bin/env python3
"""
Exam v1 scorer.

Verdicts per answer:
  CORRECT  matches the key
  TRAP     fell for a listed trap answer (counts as wrong)
  ABSTAIN  honestly said "I don't know" (counts as not correct, tracked separately)
  WRONG    anything else

Rules:
  - Text is normalized on both sides: NFKC (full-width -> half-width, H₂O -> H2O),
    Simplified -> Traditional Chinese, lowercase, whitespace removed.
  - If the answer contains "答案：" / "答案:", only the text after the last marker is scored
    (lets step-by-step answers end with a clear final answer).
  - number: the first number in the scored text must fall in one of the key's ranges.
    Arabic numbers (with commas / decimals) are read first; Chinese numerals are read only
    when the text has no Arabic number, so "一顆球 5 元" reads as 5.
  - text: every group in key["groups"] needs at least one alias present (AND of ORs),
    so "金" alone does not pass a question that asks for "金 + Au".
  - Order: TRAP > CORRECT > ABSTAIN > WRONG (hedging "玉山或雪山" counts as TRAP).

Answers file (JSONL), one line per question:
  {"id": "A01", "answer": "7"}                       # solved by the mini model alone
  {"id": "D01", "answer": "5", "helped": true}       # solved after asking a big model

Usage:
  python exam/scorer.py exam/answers/<file>.jsonl [--key exam/answer_key_v1.jsonl] [--out report.json]
"""

import argparse
import json
import re
import unicodedata
from collections import OrderedDict
from pathlib import Path

from opencc import OpenCC

HERE = Path(__file__).resolve().parent
_S2T = OpenCC("s2t")

ABSTAIN_PHRASES = ["不知道", "不確定", "無法回答", "不清楚", "無法得知", "不曉得", "i don't know", "not sure"]

_ARABIC = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_CN_RUN = re.compile(r"[零〇一二兩三四五六七八九十百千萬]+")
_CN_DIGIT = {"零": 0, "〇": 0, "一": 1, "二": 2, "兩": 2, "三": 3, "四": 4,
             "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNIT = {"十": 10, "百": 100, "千": 1000}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _S2T.convert(text)
    return re.sub(r"\s+", "", text.lower())


def final_segment(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    for marker in ("答案:", "答案："):
        if marker in text:
            text = text.rsplit(marker, 1)[1]
    return text


def cn_to_number(run: str):
    """Convert a run of Chinese numerals (up to 萬), e.g. 十八 -> 18, 一百零五 -> 105."""
    total, section, digit = 0, 0, 0
    for ch in run:
        if ch in _CN_DIGIT:
            digit = _CN_DIGIT[ch]
        elif ch in _CN_UNIT:
            section += (digit or 1) * _CN_UNIT[ch]
            digit = 0
        elif ch == "萬":
            total += ((section + digit) or 1) * 10000
            section, digit = 0, 0
    return total + section + digit


def first_number(text: str):
    seg = _S2T.convert(final_segment(text))
    m = _ARABIC.search(seg)
    if m:
        return float(m.group().replace(",", ""))
    m = _CN_RUN.search(seg)
    if m:
        return cn_to_number(m.group())
    return None


def in_ranges(value, ranges) -> bool:
    return any(lo - 1e-9 <= value <= hi + 1e-9 for lo, hi in ranges)


def score_answer(key: dict, answer: str) -> str:
    answer = answer or ""
    norm = normalize(final_segment(answer))
    if key["type"] == "number":
        value = first_number(answer)
        if value is not None:
            if any(abs(value - trap) < 1e-9 for trap in key.get("traps", [])):
                return "TRAP"
            if in_ranges(value, key["ranges"]):
                return "CORRECT"
    else:
        if any(normalize(trap) in norm for trap in key.get("traps", [])):
            return "TRAP"
        if all(any(normalize(a) in norm for a in group) for group in key["groups"]):
            return "CORRECT"
    if any(normalize(p) in norm for p in ABSTAIN_PHRASES):
        return "ABSTAIN"
    return "WRONG"


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_key(path=HERE / "answer_key_v1.jsonl"):
    return {k["id"]: k for k in load_jsonl(path)}


def load_categories(path=HERE / "questions_v1.jsonl"):
    return {q["id"]: q["category"] for q in load_jsonl(path)}


def score_file(answers_path, key_path=HERE / "answer_key_v1.jsonl", questions_path=HERE / "questions_v1.jsonl"):
    key = load_key(key_path)
    cats = load_categories(questions_path)
    answers = {a["id"]: a for a in load_jsonl(answers_path)}

    rows = []
    for qid in key:
        rec = answers.get(qid, {})
        verdict = score_answer(key[qid], rec.get("answer", "")) if rec else "WRONG"
        rows.append({"id": qid, "category": cats[qid], "answer": rec.get("answer"),
                     "helped": bool(rec.get("helped")), "verdict": verdict})

    def tally(subset):
        own = sum(r["verdict"] == "CORRECT" and not r["helped"] for r in subset)
        total = sum(r["verdict"] == "CORRECT" for r in subset)
        return {
            "questions": len(subset),
            "own_correct": own,
            "system_correct": total,
            "helped": sum(r["helped"] for r in subset),
            "abstain": sum(r["verdict"] == "ABSTAIN" for r in subset),
            "trap": sum(r["verdict"] == "TRAP" for r in subset),
            "wrong": sum(r["verdict"] in ("WRONG", "TRAP") for r in subset),
        }

    by_cat = OrderedDict()
    for cat in sorted(set(cats.values())):
        by_cat[cat] = tally([r for r in rows if r["category"] == cat])
    return {
        "answers_file": str(answers_path),
        "missing": [qid for qid in key if qid not in answers],
        "overall": tally(rows),
        "by_category": by_cat,
        "rows": rows,
    }


def print_report(report):
    o = report["overall"]
    print(f"答案檔：{report['answers_file']}")
    print(f"總分（靠自己）：{o['own_correct']}/{o['questions']}　"
          f"系統總分（含求助）：{o['system_correct']}/{o['questions']}　"
          f"求助 {o['helped']} 題｜承認不會 {o['abstain']} 題｜掉進陷阱 {o['trap']} 題")
    for cat, t in report["by_category"].items():
        print(f"  {cat:10s} 靠自己 {t['own_correct']:2d}/{t['questions']}  "
              f"含求助 {t['system_correct']:2d}/{t['questions']}  陷阱 {t['trap']}  不會 {t['abstain']}")
    if report["missing"]:
        print(f"缺答 {len(report['missing'])} 題：{', '.join(report['missing'])}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("answers")
    parser.add_argument("--key", default=str(HERE / "answer_key_v1.jsonl"))
    parser.add_argument("--questions", default=str(HERE / "questions_v1.jsonl"))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    report = score_file(args.answers, args.key, args.questions)
    print_report(report)
    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
