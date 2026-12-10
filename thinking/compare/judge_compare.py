#!/usr/bin/env python3
"""
Compare models on the same 57 questions (24 everyday + 33 held-out), plain question, greedy.

  held-out:  exact answer check (thinking/train/tasks.py)
  everyday:  same answer rules as before (thinking/answer_key_everyday.json) via judge_everyday.judge,
             then manual review overrides in thinking/compare/review_<tag>.json
             (for Qwen2.5-0.5B the earlier review of the "direct" replies is reused: same prompt, greedy)

Usage:
  python thinking/compare/judge_compare.py
Writes thinking/compare/results/compare.json and prints a summary.
"""

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from judge_everyday import judge  # noqa: E402

KEYS = json.loads((HERE.parent / "answer_key_everyday.json").read_text(encoding="utf-8"))["keys"]
CALC = set(json.loads((HERE.parent / "labels_qwen05b.json").read_text(encoding="utf-8"))["calc_questions"])
MODELS = [("qwen25_05b", "Qwen2.5-0.5B（現在用的）", HERE / "results" / "eval_qwen25_05b.json", HERE.parent / "review_qwen05b.json", "direct/",
           HERE / "review_qwen25_05b_heldout.json"),
          ("qwen35_08b", "Qwen3.5-0.8B（最新一代）", HERE / "results" / "eval_qwen35_08b.json", HERE / "review_qwen35_08b.json", "",
           HERE / "review_qwen35_08b.json"),
          ("gemma4_e2b_q4", "Gemma 4 E2B（4 位元）", HERE / "results" / "eval_gemma4_e2b_q4.json", HERE / "review_gemma4_e2b_q4.json", "",
           HERE / "review_gemma4_e2b_q4.json")]


def main():
    summary = {}
    for tag, label, path, review_path, prefix, held_review_path in MODELS:
        if not path.exists():
            print(f"skip {tag}: {path} missing")
            continue
        ev = json.loads(path.read_text(encoding="utf-8"))
        review = json.loads(review_path.read_text(encoding="utf-8"))["verdicts"] if review_path.exists() else {}
        held_fix = json.loads(held_review_path.read_text(encoding="utf-8")).get("heldout", {}) if held_review_path.exists() else {}
        held = [r for r in ev["rows"] if r["set"] == "heldout"]
        for r in held:
            if r["id"] in held_fix:
                r["ok"] = held_fix[r["id"]]["ok"]
        by_kind = {}
        for r in held:
            by_kind.setdefault(r["kind"], []).append(r["ok"])
        every = [r for r in ev["rows"] if r["set"] == "everyday"]
        verdicts = {}
        for r in every:
            auto, near = judge(KEYS[r["id"]], r["reply"])
            rv = review.get(prefix + r["id"])
            verdicts[r["id"]] = rv["verdict"] if rv else auto
            r["verdict"] = verdicts[r["id"]]
            r["auto"] = auto
        c_all = Counter(verdicts.values())
        c_calc = Counter(v for k, v in verdicts.items() if k in CALC)
        c_judge = Counter(v for k, v in verdicts.items() if k not in CALC)
        summary[tag] = {
            "label": label,
            "heldout": f"{sum(r['ok'] for r in held)}/{len(held)}",
            "heldout_by_kind": {k: f"{sum(v)}/{len(v)}" for k, v in by_kind.items()},
            "everyday": dict(c_all), "everyday_calc": dict(c_calc), "everyday_judge": dict(c_judge),
            "everyday_verdicts": verdicts,
            "avg_tokens": round(sum(r.get("tokens", 0) for r in ev["rows"]) / len(ev["rows"]), 1) if "tokens" in ev["rows"][0] else None,
            "seconds": ev.get("seconds"),
        }
        print(f"{label}: held-out {summary[tag]['heldout']} | everyday {dict(c_all)} | calc {dict(c_calc)} | judge {dict(c_judge)}")
    (HERE / "results" / "compare.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
