#!/usr/bin/env python3
"""
Judge every reply against thinking/answer_key_everyday.json (written before the replies existed).

Replies judged:
  - the six hint variants in thinking/results/variants_<tag>.json
  - the earlier two-step run (thinking/results/thinking_<tag>.json, both parts joined) as variant "two_step"

Auto verdict: correct / wrong, plus a "near" candidate flag for wrong replies whose working
contains a key number, whose final number is within 15% of the key, or that meet only part of a
text rule. Manual review in thinking/review_<tag>.json overrides any auto verdict (correct / near / wrong).

Usage:
  python thinking/judge_everyday.py [--tag qwen05b]
Writes thinking/results/judged_<tag>.json
"""

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exam"))
from scorer import first_number, normalize  # noqa: E402

NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def final_part(reply):
    t = unicodedata.normalize("NFKC", reply)
    for m in ("答案:", "答案："):
        if m in t:
            return t.rsplit(m, 1)[1].strip(), True
    return t.strip(), False


def numbers(text):
    return [float(x.replace(",", "")) for x in NUM.findall(unicodedata.normalize("NFKC", text))]


LIST = re.compile(r"^\s*(?:\d+[\.、\)．]|[-•*])\s*")


def has_phrase(text, phrase):
    """phrase occurs and is not directly negated (不/沒/別 right before it)."""
    start = 0
    while True:
        i = text.find(phrase, start)
        if i < 0:
            return False
        if i == 0 or text[i - 1] not in "不沒别別":
            return True
        start = i + 1


def judge(key, reply):
    seg, marked = final_part(reply)
    whole = normalize(reply)
    nseg = normalize(seg)
    near = False
    if key["type"] == "number":
        if marked:
            line = seg
        else:
            lines = [LIST.sub("", ln) for ln in seg.splitlines()]
            lines = [ln for ln in lines if re.search(r"\d", ln)]
            line = lines[-1] if lines else ""
        v = first_number(line)
        ok = v is not None and any(lo - 1e-6 <= v <= hi + 1e-6 for lo, hi in key["ranges"])
        if not ok and v is not None:
            target = key["ranges"][0][0]
            near = target != 0 and abs(v - target) / abs(target) <= 0.15
    elif key["type"] == "count":
        found = {w for w in key["words"] if normalize(w) in whole}
        ok = len(found) >= key["min"]
        near = not ok and len(found) == 1
    else:
        text = nseg if marked else whole
        hits = [any(normalize(a) in text for a in g) for g in key["groups"]]
        rejected = any(has_phrase(text, normalize(r)) for r in key.get("reject", []))
        ok = all(hits) and not rejected
        if ok and key.get("first_word"):
            fw = text.find(normalize(key["first_word"]))
            others = [text.find(w) for w in ("買菜", "接") if text.find(w) >= 0]
            ok = fw >= 0 and all(fw < o for o in others)
            near = not ok and fw >= 0
        if not ok and not near:
            near = (any(hits) and not all(hits)) or (all(hits) and rejected)
    if not ok and not near:
        nums = numbers(reply)
        near = any(abs(n - nv) < 1e-6 for n in nums for nv in key.get("near_values", []) if nv not in (2, 3, 4, 5, 6, 10))
    return ("correct" if ok else "wrong"), near


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="qwen05b")
    args = ap.parse_args()
    keys = json.loads((HERE / "answer_key_everyday.json").read_text(encoding="utf-8"))["keys"]
    var = json.loads((HERE / "results" / f"variants_{args.tag}.json").read_text(encoding="utf-8"))
    two = json.loads((HERE / "results" / f"thinking_{args.tag}.json").read_text(encoding="utf-8"))
    review_path = HERE / f"review_{args.tag}.json"
    review = json.loads(review_path.read_text(encoding="utf-8"))["verdicts"] if review_path.exists() else {}

    replies = [dict(r) for r in var["replies"]]
    replies += [{"variant": "two_step", "id": q["id"], "domain": q["domain"], "q": q["q"],
                 "reply": q["first_raw"] + "\n\n" + q["steps_raw"]} for q in two["questions"]]
    for r in replies:
        auto, near = judge(keys[r["id"]], r["reply"])
        r["auto"] = auto
        r["near_candidate"] = near
        rv = review.get(f"{r['variant']}/{r['id']}")
        r["verdict"] = rv["verdict"] if rv else auto
        r["review_note"] = rv.get("note", "") if rv else ""
    out = {"model": var["model"], "replies": replies}
    path = HERE / "results" / f"judged_{args.tag}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter
    c = Counter((r["variant"], r["verdict"]) for r in replies)
    for v in ["direct", "steps", "real", "givens", "check", "expert", "two_step"]:
        print(f"{v:9s} correct {c[(v, 'correct')]:2d}  near {c[(v, 'near')]:2d}  wrong {c[(v, 'wrong')]:2d}")
    print(f"near candidates among wrong: {sum(r['near_candidate'] and r['verdict'] == 'wrong' for r in replies)}")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
