#!/usr/bin/env python3
"""Draws thinking/compare/results/compare.png from results/compare.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
S = json.loads((HERE / "results" / "compare.json").read_text(encoding="utf-8"))
for name in ["Noto Sans CJK TC", "Noto Sans TC", "WenQuanYi Zen Hei", "PingFang TC", "Microsoft JhengHei"]:
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
BLUE, PALE, AMBER, GRAY, INK, MUTED, GREEN = "#257de0", "#a9cdf5", "#f2a600", "#dfe3ea", "#191919", "#666666", "#00b894"
MODELS = [("qwen25_05b", "Qwen2.5-0.5B\n（現在用的，4.9 億）"), ("qwen35_08b", "Qwen3.5-0.8B\n（最新一代，8.7 億）"),
          ("gemma4_e2b_q4", "Gemma 4 E2B\n（Google 4 位元，約 23 億）")]
KIND_ZH = {"scale": "食譜換算", "ceil": "要裝幾次", "paint": "要買幾桶", "budget": "錢夠不夠", "clock_add": "幾點結束",
           "clock_back": "倒推出門時間", "promo": "買幾送一", "split": "分帳", "trip": "開車加休息", "unit": "一步除法",
           "sleep": "跨夜睡幾小時"}

fig = plt.figure(figsize=(11.5, 15))
fig.text(0.04, 0.99, "三個小模型比一比：Qwen 舊版、Qwen 最新一代、Google Gemma 4", fontsize=23, color=INK, ha="left", va="top")
fig.text(0.04, 0.958, "同樣的題目、同樣直接問（不加提示、不開深度思考、每次選最想說的答案）。對錯都經 Claude 逐題人工確認。",
         fontsize=12.5, color=MUTED, ha="left", va="top")

ax = fig.add_axes([0.24, 0.62, 0.70, 0.30])
rows = []
for tag, label in MODELS:
    c, t = S[tag]["heldout"].split("/")
    rows.append(("33 題全新題", label, {"correct": int(c), "wrong": int(t) - int(c)}, int(t)))
for tag, label in MODELS:
    rows.append(("24 題生活題", label, S[tag]["everyday"], 24))
n = len(MODELS)
cats = [("correct", "答對", BLUE), ("lucky", "矇對", PALE), ("near", "差一點", AMBER), ("wrong", "答錯", GRAY)]
for i, (group, label, cnt, total) in enumerate(rows):
    y = i + (0.7 if i >= n else 0)
    left = 0
    for key, name, color in cats:
        m = cnt.get(key, 0)
        if m:
            ax.barh(y, m / total, left=left, color=color, height=0.62, edgecolor="white", linewidth=2)
            if m / total > 0.07:
                ax.text(left + m / total / 2, y, f"{name} {m}", ha="center", va="center", fontsize=11.5,
                        color="white" if key == "correct" else INK)
            left += m / total
    ax.text(-0.02, y, label, ha="right", va="center", fontsize=11.5, color=INK, linespacing=1.3)
ax.text(0, -0.75, "33 題全新題（沒練過、數字和情境都是新的）", fontsize=13.5, color=INK, ha="left", va="center", fontweight="bold")
ax.text(0, n - 0.15 + 0.0, "24 題生活題（之前一直在用的那 24 題）", fontsize=13.5, color=INK, ha="left", va="center", fontweight="bold")
ax.set_xlim(0, 1)
ax.set_ylim(2 * n + 0.1, -1.2)
ax.axis("off")

g = fig.add_axes([0.24, 0.20, 0.70, 0.33])
kinds = list(KIND_ZH)
for r, k in enumerate(kinds):
    for c, (tag, _) in enumerate(MODELS):
        got, tot = map(int, S[tag]["heldout_by_kind"][k].split("/"))
        for j in range(tot):
            g.scatter([c * 4 + j], [r], s=150, color=BLUE if j < got else GRAY, zorder=3)
    g.text(-1.0, r, KIND_ZH[k], ha="right", va="center", fontsize=12, color=INK)
for c, name in enumerate(["Qwen2.5-0.5B", "Qwen3.5-0.8B", "Gemma 4 E2B"]):
    g.text(c * 4 + 1, -1.3, name, ha="center", va="center", fontsize=11.5, color=MUTED)
g.set_xlim(-0.8, 11)
g.set_ylim(len(kinds) - 0.4, -1.8)
g.axis("off")
fig.text(0.04, 0.555, "33 題全新題，分題型看（每個點是一題，藍＝答對）", fontsize=13.5, color=INK, ha="left", fontweight="bold")

fig.text(0.04, 0.155, "Qwen 新一代 0.8B 跟舊版 0.5B 幾乎一樣（新題都 14 題、生活題都 8 題）；Gemma 明顯領先。", fontsize=13,
         color=INK, ha="left")
fig.text(0.04, 0.105, "要注意：Gemma 每次思考動用的參數大約是 Qwen 的 5 倍，回答平均也長很多（約 265 個字詞）；\n"
         "在這台電腦上一題約 13 秒、佔 4.9GB 記憶體。Qwen 兩版用完整精度，Gemma 用 Google 官方的 4 位元壓縮版。\n"
         "Qwen3.5-0.8B 的新架構在這台電腦上要用較慢的替代算法，一題約 27 秒。",
         fontsize=11.5, color=MUTED, ha="left", va="center", linespacing=1.6)
fig.text(0.04, 0.04, "Gemma 的 4 題「差一點」：洗衣順序、雨天交通沒做決定、感冒建議可做輕度運動（判分標準要「休息」，\n"
         "但這個回答本身有醫學依據）、分帳沒算完。資料：thinking/compare/results/、review_*.json。",
         fontsize=10.5, color=MUTED, ha="left", va="center", linespacing=1.5)
out = HERE / "results" / "compare.png"
fig.savefig(out, dpi=170, bbox_inches="tight")
print(out)
