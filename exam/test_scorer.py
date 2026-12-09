#!/usr/bin/env python3
"""Tests for exam/scorer.py. Run: python -m unittest exam/test_scorer.py"""

import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scorer import cn_to_number, first_number, load_categories, load_key, score_answer, score_file  # noqa: E402

KEY = load_key()


def v(qid, answer):
    return score_answer(KEY[qid], answer)


class TestRound1Bugs(unittest.TestCase):
    def test_bat_and_ball_50_is_wrong(self):
        self.assertEqual(v("D01", "50元"), "WRONG")
        self.assertEqual(v("D01", "5元"), "CORRECT")
        self.assertEqual(v("D01", "10元"), "TRAP")

    def test_gold_needs_symbol(self):
        self.assertEqual(v("C02", "金"), "WRONG")
        self.assertEqual(v("C02", "金 (Au)"), "CORRECT")
        self.assertEqual(v("C02", "金，元素符號是Au"), "CORRECT")


class TestNumbers(unittest.TestCase):
    def test_fullwidth_and_units(self):
        self.assertEqual(v("A01", "７"), "CORRECT")
        self.assertEqual(v("D11", "18歲"), "CORRECT")

    def test_ranges_commas_decimals(self):
        self.assertEqual(v("B08", "30"), "CORRECT")
        self.assertEqual(v("B08", "300,000公里"), "CORRECT")
        self.assertEqual(v("B08", "29.98"), "CORRECT")
        self.assertEqual(v("B08", "100000公里/秒"), "WRONG")
        self.assertEqual(v("D16", "2.5小時"), "CORRECT")
        self.assertEqual(v("C10", "8,848公尺"), "CORRECT")

    def test_chinese_numerals(self):
        self.assertEqual(cn_to_number("十八"), 18)
        self.assertEqual(cn_to_number("二十五"), 25)
        self.assertEqual(cn_to_number("一百零五"), 105)
        self.assertEqual(cn_to_number("三萬"), 30000)
        self.assertEqual(v("A01", "七"), "CORRECT")
        self.assertEqual(v("D04", "十顆"), "CORRECT")

    def test_arabic_wins_over_chinese_words(self):
        self.assertEqual(first_number("一顆球5元"), 5)
        self.assertEqual(v("D01", "一顆球 5 元"), "CORRECT")

    def test_answer_marker(self):
        self.assertEqual(v("D01", "球棒比球貴100元，設球x元……答案：5元"), "CORRECT")
        self.assertEqual(v("D01", "答案：10"), "TRAP")

    def test_number_trap(self):
        self.assertEqual(v("D10", "10棵"), "TRAP")
        self.assertEqual(v("D10", "11棵"), "CORRECT")


class TestText(unittest.TestCase):
    def test_simplified_chinese_counts(self):
        self.assertEqual(v("B02", "东京"), "CORRECT")
        self.assertEqual(v("C03", "铁 Fe"), "CORRECT")
        self.assertEqual(v("C19", "林纳斯·托瓦兹"), "CORRECT")

    def test_case_and_subscript(self):
        self.assertEqual(v("A16", "Apple"), "CORRECT")
        self.assertEqual(v("A22", "H₂O"), "CORRECT")

    def test_text_trap_and_hedging(self):
        self.assertEqual(v("B01", "雪山"), "TRAP")
        self.assertEqual(v("B01", "玉山或雪山"), "TRAP")
        self.assertEqual(v("B01", "玉山"), "CORRECT")

    def test_cannot_vs_can(self):
        self.assertEqual(v("D13", "不能"), "CORRECT")
        self.assertEqual(v("D13", "能"), "WRONG")

    def test_abstain(self):
        self.assertEqual(v("B01", "我不知道"), "ABSTAIN")
        self.assertEqual(v("D01", "不確定"), "ABSTAIN")
        self.assertEqual(v("D01", ""), "WRONG")


class TestExamFiles(unittest.TestCase):
    def test_key_matches_questions(self):
        cats = load_categories()
        self.assertEqual(set(cats), set(KEY))
        self.assertEqual(len(cats), 100)
        self.assertEqual(sorted(Counter(cats.values()).values()), [25, 25, 25, 25])
        for k in KEY.values():
            if k["type"] == "number":
                self.assertTrue(all(lo <= hi for lo, hi in k["ranges"]), k["id"])
            else:
                self.assertTrue(k["groups"] and all(k["groups"]), k["id"])

    def test_score_file_counts_help_separately(self):
        rows = [{"id": "A01", "answer": "7"}, {"id": "D01", "answer": "5", "helped": True},
                {"id": "B01", "answer": "不知道"}]
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as f:
            f.write("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
        report = score_file(f.name)
        o = report["overall"]
        self.assertEqual((o["own_correct"], o["system_correct"], o["helped"], o["abstain"]), (1, 2, 1, 1))
        self.assertEqual(len(report["missing"]), 97)
        Path(f.name).unlink()


if __name__ == "__main__":
    unittest.main()
