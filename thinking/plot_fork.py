#!/usr/bin/env python3
"""Draws thinking/results/fork_<tag>.png: where correct, near and wrong replies part ways."""
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
tag = sys.argv[1] if len(sys.argv) > 1 else "qwen05b"
judged = json.loads((HERE / "results" / f"judged_{tag}.json").read_text(encoding="utf-8"))["replies"]
review = json.loads((HERE / f"review_{tag}.json").read_text(encoding="utf-8"))["verdicts"]
paths = json.loads((HERE / f"paths_{tag}.json").read_text(encoding="utf-8"))["correct"]
calc = set(json.loads((HERE / f"labels_{tag}.json").read_text(encoding="utf-8"))["calc_questions"])

for name in ["Noto Sans CJK TC", "Noto Sans TC", "WenQuanYi Zen Hei", "PingFang TC", "Microsoft JhengHei"]:
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
BLUE, AMBER, GRAY, INK, MUTED, LINE = "#257de0", "#f2a600", "#9aa3b2", "#191919", "#666666", "#c2c2c2"

V = {(r["variant"], r["id"]): r["verdict"] for r in judged}
near_type = {k: rv["note"][:2] for k, rv in review.items() if rv["verdict"] == "near"}
calc_correct_r = sum(1 for k, p in paths.items() if k.split("/")[1] in calc and "R" in p)
calc_wrong = sum(1 for (v, i), x in V.items() if x == "wrong" and i in calc)
n1 = sum(1 for k, t in near_type.items() if t == "N1" and k.split("/")[1] in calc)
n2 = sum(1 for k, t in near_type.items() if t == "N2" and k.split("/")[1] in calc)
j_correct = sum(1 for (v, i), x in V.items() if x == "correct" and i not in calc)
j_near = sum(1 for (v, i), x in V.items() if x == "near" and i not in calc)
j_wrong = sum(1 for (v, i), x in V.items() if x == "wrong" and i not in calc)
lucky = sum(1 for x in V.values() if x == "lucky")
calc_total = sum(1 for (v, i) in V if i in calc)
left_out = calc_total - calc_correct_r - calc_wrong - n1 - n2

fig = plt.figure(figsize=(11.5, 13.2))
fig.text(0.04, 0.99, "答對、差一點、答錯，是在哪裡分岔的？", fontsize=23, color=INK, ha="left", va="top")
fig.text(0.04, 0.957, "差一點的回答，走的是跟答對同一條路，只差最後一步；答錯的，第一步就走岔了。",
         fontsize=14, color=MUTED, ha="left", va="top")


def panel(rect, title):
    ax = fig.add_axes(rect)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.text(0, 96, title, fontsize=16, color=INK, ha="left", va="center", fontweight="bold")
    return ax


def box(ax, x, y, w, h, text, edge=INK, fill="white", size=13, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.8", fc=fill, ec=edge, lw=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.45)


def arrow(ax, a, b, label="", color=INK, lx=0, ly=0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=15, lw=2, color=color))
    if label:
        ax.text((a[0] + b[0]) / 2 + lx, (a[1] + b[1]) / 2 + ly, label, fontsize=12, color=color, ha="center", va="center")


def end(ax, x, y, w, h, title, count, note, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.8", fc=color, ec=color, lw=2))
    ax.text(x + w / 2, y + h * 0.7, f"{title}  {count} 次", ha="center", va="center", fontsize=14,
            color="white" if color != AMBER else INK, fontweight="bold")
    ax.text(x + w / 2, y + h * 0.3, note, ha="center", va="center", fontsize=11.5,
            color="white" if color != AMBER else INK, linespacing=1.4)


a = panel([0.03, 0.50, 0.94, 0.42], "要計算的題")
box(a, 1, 68, 18, 16, "題目", size=14)
box(a, 26, 68, 28, 16, "① 找到一個對的關係了嗎？\n（例：每人份 = 300 ÷ 4）", edge=BLUE)
arrow(a, (19.8, 76), (25.2, 76))
end(a, 26, 32, 28, 18, "答錯", calc_wrong, "沒找到，直接把題目的\n數字湊在一起（6 × 45…）", GRAY)
arrow(a, (40, 67.2), (40, 50.8), "沒有", lx=4)
box(a, 61, 68, 20, 16, "② 算出關鍵量\n（每人 75 克）", edge=BLUE)
arrow(a, (54.8, 76), (60.2, 76), "有", ly=3)
box(a, 61, 36, 38, 16, "③ 把算出來的數字接回答案、\n放回生活了嗎？（不能買半桶 → 3 桶）", edge=BLUE)
arrow(a, (71, 67.2), (71, 52.8))
end(a, 61, 2, 17, 22, "答對", calc_correct_r, "接上了\n（450 克）", BLUE)
end(a, 81, 2, 18, 22, "差一點", n1 + n2, f"算對卻寫錯 {n1}\n取整方向錯 {n2}", AMBER)
arrow(a, (69, 35.2), (69, 24.8), "有", lx=-3)
arrow(a, (90, 35.2), (90, 24.8), "沒有", lx=4)
a.text(1, 18, "答對和差一點\n前兩步完全一樣", fontsize=13, color=BLUE, ha="left", va="center", fontweight="bold", linespacing=1.4)

b = panel([0.03, 0.12, 0.94, 0.33], "要做判斷的題")
box(b, 1, 62, 18, 18, "題目", size=14)
box(b, 26, 62, 28, 18, "① 抓到一個重點了嗎？\n（例：感冒就該休息）", edge=BLUE)
arrow(b, (19.8, 71), (25.2, 71))
end(b, 26, 12, 28, 26, "答錯", j_wrong, "沒抓到：列一堆「要考慮…」，\n不做決定或鬼打牆", GRAY)
arrow(b, (40, 61.2), (40, 38.8), "沒有", lx=4)
box(b, 61, 62, 38, 18, "② 題目的條件都顧到了嗎？\n（15 度又下雨：保暖＋防雨）", edge=BLUE)
arrow(b, (54.8, 71), (60.2, 71), "有", ly=3)
end(b, 61, 12, 17, 26, "答對", j_correct, "直接給出\n具體決定", BLUE)
end(b, 81, 12, 18, 26, "差一點", j_near, "只顧一個條件\n（只想到雨衣）", AMBER)
arrow(b, (69, 61.2), (69, 38.8), "有", lx=-3)
arrow(b, (90, 61.2), (90, 38.8), "只顧一個", lx=6)

fig.text(0.04, 0.085, "所以：要把「差一點」變成「答對」，不用教它新東西，只要補最後一步——\n"
         "把自己算出來的數字接回答案、把題目的每個條件都顧到。答錯的則要從第一步「找對關係」開始。",
         fontsize=13.5, color=INK, ha="left", va="center", linespacing=1.6)
fig.text(0.04, 0.03, f"計算題另有 {left_out} 次未畫進圖：只給答案沒過程、矇對、找到關係卻只顧一個條件等。"
         f"全部 168 次裡矇對 {lucky} 次（答案對但理由錯）。\n資料：thinking/review_{tag}.json、thinking/paths_{tag}.json。",
         fontsize=10.5, color=MUTED, ha="left", va="center", linespacing=1.5)
out = HERE / "results" / f"fork_{tag}.png"
fig.savefig(out, dpi=170, bbox_inches="tight")
print(out, dict(calc_correct_r=calc_correct_r, calc_wrong=calc_wrong, n1=n1, n2=n2, j=(j_correct, j_near, j_wrong), left_out=left_out))
