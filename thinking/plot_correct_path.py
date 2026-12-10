#!/usr/bin/env python3
"""Draws thinking/results/correct_path_<tag>.png: the common path of correct answers, near misses, and the hint grid."""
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
qs = json.loads((HERE / "everyday_questions.json").read_text(encoding="utf-8"))
judged = json.loads((HERE / "results" / f"judged_{tag}.json").read_text(encoding="utf-8"))["replies"]
review = json.loads((HERE / f"review_{tag}.json").read_text(encoding="utf-8"))["verdicts"]
paths = json.loads((HERE / f"paths_{tag}.json").read_text(encoding="utf-8"))["correct"]
calc = set(json.loads((HERE / f"labels_{tag}.json").read_text(encoding="utf-8"))["calc_questions"])

for name in ["Noto Sans CJK TC", "Noto Sans TC", "WenQuanYi Zen Hei", "PingFang TC", "Microsoft JhengHei"]:
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
BLUE, PALE, AMBER, GRAY, RED, INK, MUTED, LINE = "#257de0", "#a9cdf5", "#f2a600", "#e4e7ee", "#ec4647", "#191919", "#666666", "#c2c2c2"

V = {(r["variant"], r["id"]): r["verdict"] for r in judged}
verdicts = Counter(V.values())
cc = [k for k in paths if k.split("/")[1] in calc]
reasoned = [k for k in cc if paths[k] not in ("Z", "AH")]
r_right = sum("R" in paths[k] for k in reasoned)
near_calc = sum(1 for (v, i), x in V.items() if x == "near" and i in calc)
wrong_calc = sum(1 for (v, i), x in V.items() if x == "wrong" and i in calc)
judge_correct = sum(1 for k in paths if k.split("/")[1] not in calc)
near_types = Counter(rv["note"][:2] for rv in review.values() if rv["verdict"] == "near")

fig = plt.figure(figsize=(11.5, 19))
fig.text(0.04, 0.995, "迷你模型答對時的共同思路", fontsize=24, color=INK, ha="left", va="top")
fig.text(0.04, 0.973, f"同樣 24 題生活問題，用 7 種不同的提示問（每種只教「怎麼想」，不給答案），共 {len(V)} 次回答：\n"
         f"答對 {verdicts['correct']} 次、矇對 {verdicts['lucky']} 次（答案對但理由錯）、差一點 {verdicts['near']} 次、答錯 {verdicts['wrong']} 次。",
         fontsize=12.5, color=MUTED, ha="left", va="top", linespacing=1.6)

ax = fig.add_axes([0.03, 0.60, 0.94, 0.33])
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")


def box(x, y, w, h, title, example, color=BLUE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=2", fc="white", ec=color, lw=2.2))
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=14, color=INK)
    ax.text(x + w / 2, y + h * 0.27, example, ha="center", va="center", fontsize=11.5, color=MUTED)


def arrow(x1, x2, y):
    ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle="-|>", mutation_scale=16, lw=2, color=INK))


ax.text(0, 97, "計算題答對時：三步，關鍵在第一步", fontsize=16, color=INK, ha="left", va="center", fontweight="bold")
box(1, 70, 28, 18, "① 找到一個對的關係", "每人份 = 300 ÷ 4")
box(36, 70, 28, 18, "② 算出那個關鍵量", "每人 75 克")
box(71, 70, 28, 18, "③ 接到答案、放回生活", "75 × 6 = 450 克\n不能買半桶 → 進位成 3 桶")
arrow(29.8, 35.2, 79)
arrow(64.8, 70.2, 79)

ax.text(0, 61, "有沒有走第 ① 步，幾乎決定了對錯：", fontsize=13.5, color=INK, ha="left", va="center")
rows = [("答對（有寫過程的）", r_right, len(reasoned), BLUE, "找到對的關係"),
        ("差一點", near_calc, near_calc, AMBER, "都找到了，卡在第 ③ 步"),
        ("答錯", 0, wrong_calc, LINE, "沒找到，直接把數字湊在一起")]
for k, (label, have, total, color, note) in enumerate(rows):
    y = 52 - k * 8
    ax.text(0, y, label, fontsize=12.5, color=INK, ha="left", va="center")
    ax.add_patch(plt.Rectangle((17, y - 2.2), 40, 4.4, fc=GRAY, ec="none"))
    if have:
        ax.add_patch(plt.Rectangle((17, y - 2.2), 40 * have / total, 4.4, fc=color, ec="none"))
    ax.text(59, y, f"{have} / {total}", fontsize=12.5, color=INK, ha="left", va="center")
    ax.text(68, y, note, fontsize=12, color=MUTED, ha="left", va="center")

ax.text(0, 22, "判斷題答對時：抓住一個重點，直接做決定", fontsize=16, color=INK, ha="left", va="center", fontweight="bold")
ax.text(0, 13, f"{judge_correct} 次答對都是這樣：「感冒就該休息 → 不要去健身房」「已經跟家人約了 → 婉拒同事」\n"
        "「洗衣機自己會洗 → 先丟衣服再去買菜」。答錯時則是列一堆「要考慮…」，最後不做決定。",
        fontsize=12.5, color=INK, ha="left", va="center", linespacing=1.6)
ax.text(0, 2, f"50 次答對裡，「回頭檢查」一次都沒有：它答對不是靠檢查，而是第一步就找對方向。",
        fontsize=12.5, color=RED, ha="left", va="center")

cards = fig.add_axes([0.03, 0.405, 0.94, 0.175])
cards.set_xlim(0, 100)
cards.set_ylim(0, 100)
cards.axis("off")
cards.text(0, 95, f"差一點就對的 {verdicts['near']} 次，卡在 3 個地方", fontsize=16, color=INK, ha="left", va="center", fontweight="bold")
info = [("算對了，最後卻寫錯", near_types.get("N1", 0),
         "自己寫出「剩下 10 平方公尺\n要另外買一桶」，\n答案卻寫 2 桶"),
        ("不能半次，卻往下算", near_types.get("N2", 0),
         "算出 2.5 次、也說\n「不能洗半次」，\n結果答 2 次"),
        ("兩個條件只顧一個", near_types.get("N3", 0),
         "15 度又下雨，只想到穿雨衣；\n早上冷中午熱，只想到保暖")]
for k, (title, n, ex) in enumerate(info):
    x = 1 + k * 33.3
    cards.add_patch(FancyBboxPatch((x, 4), 30, 76, boxstyle="round,pad=0.4,rounding_size=2", fc="#fff8e6", ec=AMBER, lw=1.6))
    cards.text(x + 15, 68, title, ha="center", va="center", fontsize=14, color=INK)
    cards.text(x + 15, 52, f"{n} 次", ha="center", va="center", fontsize=18, color=INK, fontweight="bold")
    cards.text(x + 15, 24, ex, ha="center", va="center", fontsize=11.5, color=MUTED, linespacing=1.5)

g = fig.add_axes([0.25, 0.075, 0.72, 0.285])
cols = [("direct", "直接問"), ("steps", "一步一步想"), ("real", "想像真的\n發生在你身上"), ("givens", "先列條件"),
        ("check", "答完檢查"), ("expert", "當有經驗\n的人"), ("two_step", "先別回答\n（上一輪）")]
colors = {"correct": BLUE, "lucky": PALE, "near": AMBER, "wrong": GRAY}
for r, q in enumerate(qs):
    for c, (v, _) in enumerate(cols):
        g.add_patch(plt.Rectangle((c + 0.08, r + 0.1), 0.84, 0.8, fc=colors[V[(v, q["id"])]], ec="none"))
    n = sum(V[(v, q["id"])] == "correct" for v, _ in cols)
    g.text(len(cols) + 0.15, r + 0.5, str(n), ha="left", va="center", fontsize=10.5, color=INK if n else RED)
g.set_xlim(0, len(cols) + 0.6)
g.set_ylim(len(qs), -0.1)
g.set_xticks([c + 0.5 for c in range(len(cols))])
g.set_xticklabels([t for _, t in cols], fontsize=10.5)
g.xaxis.tick_top()
g.set_yticks([r + 0.5 for r in range(len(qs))])
g.set_yticklabels([q["q"][:13] + ("…" if len(q["q"]) > 13 else "") for q in qs], fontsize=10)
g.tick_params(length=0)
for s in g.spines.values():
    s.set_visible(False)
for r in range(3, len(qs), 3):
    g.axhline(r, color="white", lw=3)
for c, (v, _) in enumerate(cols):
    n = sum(V[(v, q["id"])] == "correct" for q in qs)
    g.text(c + 0.5, len(qs) + 0.8, str(n), ha="center", va="center", fontsize=11.5, color=INK)
g.text(-0.2, len(qs) + 0.8, "答對次數", ha="right", va="center", fontsize=11, color=MUTED)
g.text(len(cols) + 0.15, -0.9, "答對", ha="left", va="center", fontsize=10, color=MUTED)
for d in range(0, len(qs), 3):
    fig.text(0.012, 0.075 + 0.285 * (1 - (d + 1.5) / (len(qs) + 0.1)), qs[d]["domain"], fontsize=12, color=INK,
             ha="left", va="center", fontweight="bold")
fig.text(0.04, 0.385, "每一題 × 每一種提示的結果", fontsize=16, color=INK, ha="left", fontweight="bold")
lx = 0.40
for k, (key, label) in enumerate([("correct", "答對"), ("lucky", "矇對"), ("near", "差一點"), ("wrong", "答錯")]):
    fig.patches.append(plt.Rectangle((lx + k * 0.12, 0.3815), 0.016, 0.009, fc=colors[key], ec="none",
                                     transform=fig.transFigure, figure=fig))
    fig.text(lx + k * 0.12 + 0.022, 0.386, label, fontsize=12, color=INK, ha="left", va="center")
never = [q["q"][:10] for q in qs if not any(V[(v, q["id"])] == "correct" for v, _ in cols)]
fig.text(0.04, 0.0, f"怎麼問都沒答對過的 {len(never)} 題，都要「兩步」或「倒著想」：倒推起床時間、時間加法、買二送一、"
         "分帳、跨夜睡眠時數、只有 30 分鐘排先後。\n判分標準在提問前就寫好（thinking/answer_key_everyday.json），再由 Claude 逐題人工確認"
         "（thinking/review_qwen05b.json）。", fontsize=10.5, color=MUTED, ha="left", va="bottom", linespacing=1.5)

out = HERE / "results" / f"correct_path_{tag}.png"
fig.savefig(out, dpi=170, bbox_inches="tight")
print(out, "never correct:", never)
