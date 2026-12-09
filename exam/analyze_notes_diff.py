#!/usr/bin/env python3
"""
Compare mini_qwen05b_baseline_v1.json vs mini_qwen05b_notes_v1.json:
  - Per-category score gain
  - Flipped WRONG -> CORRECT (saved by notes)
  - Regressed CORRECT -> WRONG (hurt by distractors / prompt shift)
  - Remaining WRONG in B/C even when KB was triggered (reading/distractor failures)
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    base = json.loads((HERE / "results" / "mini_qwen05b_baseline_v1.json").read_text(encoding="utf-8"))
    notes = json.loads((HERE / "results" / "mini_qwen05b_notes_v1.json").read_text(encoding="utf-8"))
    ans_meta = {
        json.loads(line)["id"]: json.loads(line)
        for line in (HERE / "answers" / "mini_qwen05b_notes_v1.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

    base_rows = {r["id"]: r for r in base["rows"]}
    notes_rows = {r["id"]: r for r in notes["rows"]}

    gained, regressed, still_wrong_kb = [], [], []
    for qid, nr in notes_rows.items():
        br = base_rows[qid]
        meta = ans_meta.get(qid, {})
        if br["verdict"] != "CORRECT" and nr["verdict"] == "CORRECT":
            gained.append((qid, br["answer"], nr["answer"], meta.get("kb_used"), meta.get("note_ids")))
        elif br["verdict"] == "CORRECT" and nr["verdict"] != "CORRECT":
            regressed.append((qid, br["answer"], nr["answer"], meta.get("kb_used"), meta.get("note_ids")))
        elif nr["verdict"] != "CORRECT" and qid[0] in ("B", "C"):
            still_wrong_kb.append((qid, nr["answer"], nr["verdict"], meta.get("kb_used"), meta.get("top_score"), meta.get("note_ids")))

    print(f"Baseline: {base['overall']['own_correct']}/100  -->  With Notes: {notes['overall']['own_correct']}/100")
    for cat in base["by_category"]:
        b_c = base["by_category"][cat]["own_correct"]
        n_c = notes["by_category"][cat]["own_correct"]
        print(f"  {cat}: {b_c}/25 -> {n_c}/25 ({n_c - b_c:+d})")

    print(f"\nGained (WRONG -> CORRECT): {len(gained)}")
    for item in gained:
        print("  +", item)
    print(f"\nRegressed (CORRECT -> WRONG): {len(regressed)}")
    for item in regressed:
        print("  -", item)
    print(f"\nStill wrong in B/C: {len(still_wrong_kb)}")
    for item in still_wrong_kb:
        print("  ?", item)


if __name__ == "__main__":
    main()
