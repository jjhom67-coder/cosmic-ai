#!/usr/bin/env python3
"""Draws thinking/results/common_path_<tag>.png from the questions and labels (Traditional Chinese)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
tag = sys.argv[1] if len(sys.argv) > 1 else "qwen05b"
qs = json.loads((HERE / "everyday_questions.json").read_text(encoding="utf-8"))
lab = json.loads((HERE / f"labels_{tag}.json").read_text(encoding="utf-8"))
L = lab["labels"]
calc = set(lab["calc_questions"])
ids = [q["id"] for q in qs]
open_q = [i for i in ids if i not in calc]

for name in ["Noto Sans CJK TC", "Noto Sans TC", "WenQuanYi Zen Hei", "PingFang TC", "Microsoft JhengHei"]:
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
BLUE, RED, INK, MUTED, LINE, FAINT = "#257de0", "#ec4647", "#191919", "#666666", "#c2c2c2", "#eef1f6"


def has(i, code):
    return code in L[i]["moves"] or code in L[i]["flags"]


def count(group, code):
    return sum(has(i, code) for i in group)


n, nc, no = len(ids), len(calc), len(open_q)
fig = plt.figure(figsize=(11, 15.5))
fig.text(0.05, 0.995, "迷你模型在 8 種生活問題裡的共同思路", fontsize=22, color=INK, ha="left", va="top")
fig.text(0.05, 0.962, f"問了 {n} 題生活問題（買東西、時間、做菜、交通、健康、家務、人際、穿衣各 3 題）。\n"
         "沒給答案，只分兩步問它：先要搞清楚什麼？再來怎麼一步一步想？",
         fontsize=12, color=MUTED, ha="left", va="top", linespacing=1.5)

ax = fig.add_axes([0.03, 0.55, 0.94, 0.37])
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")


def box(x, y, w, h, title, sub, color=BLUE, faded=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=2.2",
                                fc="white" if not faded else FAINT, ec=color if not faded else LINE,
                                lw=2.2 if not faded else 1.4, ls="-" if not faded else (0, (4, 3))))
    ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=13.5,
            color=INK if not faded else MUTED)
    ax.text(x + w / 2, y + h * 0.26, sub, ha="center", va="center", fontsize=12,
            color=color if not faded else MUTED, fontweight="bold")


def arrow(x1, y1, x2, y2, color=INK, dashed=False, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16, lw=2,
                                 color=color, ls=(0, (4, 3)) if dashed else "-",
                                 connectionstyle=f"arc3,rad={rad}"))


ax.text(0, 97, f"叫它「先別回答」，{n} 題裡有 {count(ids, 'X1')} 題還是忍不住直接講答案。",
        fontsize=14, color=RED, ha="left", va="center")

ax.text(0, 86, f"要計算的題（{nc} 題）", fontsize=15, color=INK, ha="left", va="center", fontweight="bold")
y, h, w = 64, 15, 25
box(1, y, w, h, "① 把題目的數字抄一遍", f"{count(calc, 'A')} / {nc} 題")
box(37, y, w, h, "② 抓一個熟悉的算法", f"{count(calc, 'D')} / {nc} 題")
box(73, y, w, h, "③ 馬上下結論", f"{count(calc, 'H')} / {nc} 題")
arrow(27, y + h / 2, 36, y + h / 2)
arrow(63, y + h / 2, 72, y + h / 2)
box(37, 42, w, 12, "回頭檢查合不合理", f"{count(calc, 'G')} / {nc} 題", faded=True)
arrow(85.5, y - 0.5, 63.5, 49, color=LINE, dashed=True, rad=-0.25)
ax.text(78, 47, "幾乎從沒走這條", fontsize=11.5, color=MUTED, ha="left", va="center")
ax.text(1, 45, f"結果：{nc} 題裡\n算錯 {count(calc, 'X2')} 題", fontsize=13, color=RED, ha="left", va="center")

ax.text(0, 31, f"要做判斷的題（{no} 題）", fontsize=15, color=INK, ha="left", va="center", fontweight="bold")
listing = sum(has(i, "E") or has(i, "C") for i in open_q)
no_decision = sum(not has(i, "H") for i in open_q)
box(1, 9, w + 4, 15, "① 列一堆「要考慮…」\n或想一句常識", f"{listing} / {no} 題")
box(41, 9, w - 2, 15, "② 做不出具體決定", f"{no_decision} / {no} 題", color=RED)
box(74, 9, w - 1, 15, "或開始鬼打牆\n同一句一直重複", f"{count(open_q, 'X3')} / {no} 題", color=RED)
arrow(31, 16.5, 40, 16.5)
arrow(65, 16.5, 73, 16.5)

g = fig.add_axes([0.30, 0.05, 0.67, 0.43])
cols = [("A", "抄數字"), ("B", "定目標"), ("C", "想常識"), ("D", "套算法"), ("E", "列考量"), ("F", "比較"),
        ("G", "回頭檢查"), ("H", "下結論"), ("X1", "先講答案"), ("X2", "算錯"), ("X3", "鬼打牆")]
for r, i in enumerate(ids):
    for c, (code, _) in enumerate(cols):
        on = has(i, code)
        color = (RED if code.startswith("X") else BLUE) if on else "white"
        g.add_patch(plt.Rectangle((c + 0.12, r + 0.12), 0.76, 0.76, fc=color, ec=color if on else "#dfe3ea", lw=1))
g.set_xlim(0, len(cols))
g.set_ylim(len(ids), -0.2)
g.set_xticks([c + 0.5 for c in range(len(cols))])
g.set_xticklabels([t for _, t in cols], fontsize=11.5)
g.xaxis.tick_top()
g.set_yticks([r + 0.5 for r in range(len(ids))])
g.set_yticklabels([q["q"][:12] + ("…" if len(q["q"]) > 12 else "") for q in qs], fontsize=10.5)
for s in g.spines.values():
    s.set_visible(False)
g.tick_params(length=0)
g.axvline(8, color=LINE, lw=1)
for r in range(3, len(ids), 3):
    g.axhline(r, color=LINE, lw=0.8)
for d in range(0, len(ids), 3):
    fig.text(0.015, 0.05 + 0.43 * (1 - (d + 1.6) / (len(ids) + 0.2)), qs[d]["domain"], fontsize=12.5, color=INK,
             ha="left", va="center", fontweight="bold")
for c, (code, _) in enumerate(cols):
    g.text(c + 0.5, len(ids) + 0.9, str(count(ids, code)), ha="center", va="center", fontsize=11.5,
           color=RED if code.startswith("X") else INK)
g.text(-0.3, len(ids) + 0.9, f"{n} 題合計", ha="right", va="center", fontsize=11.5, color=MUTED)
fig.text(0.05, 0.505, "每一題的思考動作（藍＝有出現，紅＝毛病）：8 種生活問題，都是同一副骨架", fontsize=14,
         color=INK, ha="left")
fig.text(0.05, 0.012, "標註：Claude 依固定分類逐題閱讀模型的兩段回答（thinking/labels_qwen05b.json）。"
         "模型：Qwen2.5-0.5B-Instruct。", fontsize=10.5, color=MUTED, ha="left")

out = HERE / "results" / f"common_path_{tag}.png"
fig.savefig(out, dpi=170, bbox_inches="tight")
print(out)
