#!/usr/bin/env python3
"""Draws thinking/results/shared_core_<tag>.png: what all correct replies have in common."""
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
tag = sys.argv[1] if len(sys.argv) > 1 else "qwen05b"
judged = json.loads((HERE / "results" / f"judged_{tag}.json").read_text(encoding="utf-8"))["replies"]
qtext = {q["id"]: q["q"] for q in json.loads((HERE / "everyday_questions.json").read_text(encoding="utf-8"))}

# How many steps each question needs (Claude's classification, before looking at which hints won).
STEPS = {"一步就到": ["cook2", "health1", "health3", "time2", "people1", "people3", "wear3", "cook3", "move3"],
         "要走兩步": ["cook1", "shop2", "shop3", "move1", "home1", "home2", "wear1", "wear2"],
         "要轉彎或倒著想": ["shop1", "time1", "time3", "move2", "health2", "people2", "home3"]}
# The core every correct reply to that question shares (read off the replies).
CORE = [("cook2", "每 1 杯米配 1.2 杯水 → 3 × 1.2 = 3.6 杯"),
        ("cook1", "每人份 300 ÷ 4 = 75 克 → 75 × 6 = 450 克"),
        ("health1", "2000 ÷ 250 = 8 杯"),
        ("home2", "40 ÷ 15 = 2.67 → 不能買半桶 → 3 桶"),
        ("shop2", "每公斤：A 120 元、B 113 元 → B 划算"),
        ("health3", "運動會讓喉嚨痛更嚴重 → 先休息、不要去"),
        ("people3", "已經跟家人約好 → 抱歉，不能去"),
        ("cook3", "現有的蛋 → 炒蛋（番茄炒蛋）"),
        ("people1", "挑一樣具體的東西（書、蛋糕）"),
        ("time2", "照題目寫的順序：洗衣 → 買菜 → 接小孩")]
VARIANTS = [("direct", "直接\n問"), ("steps", "一步一\n步想"), ("real", "想像真\n的發生"), ("givens", "先列\n條件"),
            ("check", "答完\n檢查"), ("expert", "有經驗\n的人"), ("two_step", "先別\n回答")]

for name in ["Noto Sans CJK TC", "Noto Sans TC", "WenQuanYi Zen Hei", "PingFang TC", "Microsoft JhengHei"]:
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
BLUE, PALE, AMBER, GRAY, INK, MUTED, LINE = "#257de0", "#a9cdf5", "#f2a600", "#dfe3ea", "#191919", "#666666", "#c2c2c2"
V = {(r["variant"], r["id"]): r["verdict"] for r in judged}

fig = plt.figure(figsize=(12, 14.5))
fig.text(0.03, 0.99, "所有答對的回答，共通點是什麼？", fontsize=24, color=INK, ha="left", va="top")
fig.text(0.03, 0.958, "共通點 1：同一題不管用哪種提示，答對時用的都是同一條核心算式或理由。提示不會教它新想法，只決定它有沒有走上那條路。",
         fontsize=13, color=INK, ha="left", va="top")

ax = fig.add_axes([0.03, 0.47, 0.94, 0.43])
ax.set_xlim(0, 100)
ax.set_ylim(len(CORE) + 1.4, -0.2)
ax.axis("off")
x0, dx = 22, 4.3
for c, (_, label) in enumerate(VARIANTS):
    ax.text(x0 + c * dx + 0.9, 0.2, label, ha="center", va="center", fontsize=10, color=MUTED, linespacing=1.2)
ax.text(x0 + len(VARIANTS) * dx + 1.5, 0.2, "答對時共同的核心（每一次答對都一樣）", fontsize=12.5, color=MUTED, ha="left", va="center")
for r, (qid, core) in enumerate(CORE):
    y = r + 1
    q = qtext[qid]
    ax.text(0, y, q[:13] + ("…" if len(q) > 13 else ""), fontsize=11.5, color=INK, ha="left", va="center")
    n = 0
    for c, (v, _) in enumerate(VARIANTS):
        ok = V[(v, qid)] == "correct"
        n += ok
        ax.scatter([x0 + c * dx + 0.9], [y], s=150 if ok else 40, color=BLUE if ok else GRAY, zorder=3)
    ax.text(x0 + len(VARIANTS) * dx + 1.5, y, f"{core}", fontsize=12.5, color=INK, ha="left", va="center")
ax.set_aspect("auto")
ax.text(0, len(CORE) + 1.1, "藍點＝這種提示下答對。最後一題要小心：題目本身就照「洗衣、買菜、接小孩」的順序寫，它答對可能只是照抄順序。",
        fontsize=11, color=MUTED, ha="left", va="center")

fig.text(0.03, 0.43, "共通點 2：答對的題目，核心都很短，而且順著題目方向走。一步就到的最常對；兩步的常停在第一步；要轉彎的從沒對過。",
         fontsize=13, color=INK, ha="left", va="top")
b = fig.add_axes([0.20, 0.17, 0.62, 0.22])
cats = [("correct", "答對", BLUE), ("lucky", "矇對", PALE), ("near", "差一點", AMBER), ("wrong", "答錯", GRAY)]
for row, (gname, qids) in enumerate(STEPS.items()):
    cnt = Counter(V[(v, q)] for q in qids for v, _ in VARIANTS)
    total = sum(cnt.values())
    left = 0
    for key, label, color in cats:
        w = cnt[key] / total
        if w:
            b.barh(row, w, left=left, color=color, height=0.55, edgecolor="white", linewidth=2)
            if w >= 0.06:
                b.text(left + w / 2, row, f"{label}\n{cnt[key] * 100 // total}%", ha="center", va="center", fontsize=11,
                       color="white" if key in ("correct",) else INK, linespacing=1.2)
        left += w
    b.text(-0.02, row, f"{gname}\n（{len(qids)} 題 × 7 種提示）", ha="right", va="center", fontsize=12, color=INK, linespacing=1.4)
b.set_xlim(0, 1)
b.set_ylim(2.6, -0.6)
b.axis("off")
fig.text(0.20, 0.155, "例：一步就到＝3 杯米要幾杯水、感冒要不要運動；要走兩步＝6 人份麵粉（先算每人份再乘）、"
         "要買幾桶油漆（先除再進位）；\n要轉彎或倒著想＝倒推幾點起床、買二送一、分帳、跨夜睡幾小時。",
         fontsize=10.5, color=MUTED, ha="left", va="top", linespacing=1.5)

fig.text(0.03, 0.085, "一句話：它答對的時候，都是「抓住一個對的關係或一句常識，順著題目一步接到答案」。\n"
         "步驟一多（要走第二步）就容易停在半路變成差一點；要轉彎或倒著想，它就完全找不到路。",
         fontsize=14, color=INK, ha="left", va="center", linespacing=1.6)
fig.text(0.03, 0.025, "題目步數分類與「共同核心」由 Claude 整理（thinking/plot_shared_core.py）；對錯判定見 thinking/review_qwen05b.json。",
         fontsize=10, color=MUTED, ha="left", va="center")
out = HERE / "results" / f"shared_core_{tag}.png"
fig.savefig(out, dpi=170, bbox_inches="tight")
print(out)
