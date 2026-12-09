#!/usr/bin/env python3
"""Draws formula/results/grokking_p<P>.png from grokking_p<P>.json (labels in Traditional Chinese)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
p = int(sys.argv[1]) if len(sys.argv) > 1 else 97
d = json.loads((HERE / "results" / f"grokking_p{p}.json").read_text(encoding="utf-8"))

for name in ["Noto Sans CJK TC", "Noto Sans TC", "WenQuanYi Zen Hei", "PingFang TC", "Microsoft JhengHei"]:
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2",
                     "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
                     "font.size": 12})
BLUE, GRAY, INK, MUTED = "#257de0", "#9aa3b2", "#191919", "#666666"

steps = [r["step"] for r in d["log"]]
train = [100 * r["train_acc"] for r in d["log"]]
test = [100 * r["test_acc"] for r in d["log"]]
mem, found = d["memorized_at"], d["formula_found_at"]

fig = plt.figure(figsize=(10, 8.6))
gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1], hspace=0.55, wspace=0.18)
fig.suptitle("小 AI 從「背答案」到「找到公式」", fontsize=20, color=INK, x=0.06, ha="left", y=0.985)
fig.text(0.06, 0.935, f"題目：時鐘上的加法（a + b 超過 {p} 就繞回來）。只給它 {d['train_pairs']:,} 題練習，"
         f"另外 {d['unseen_pairs']:,} 題它從沒見過。", fontsize=12, color=MUTED, ha="left")

ax = fig.add_subplot(gs[0, :])
ax.axvspan(mem, found, color="#f2f4f8", zorder=0)
ax.plot(steps, train, color=GRAY, lw=2, label="練習過的題目")
ax.plot(steps, test, color=BLUE, lw=2.4, label="從沒見過的題目")
ax.set_xlim(0, steps[-1])
ax.set_ylim(0, 105)
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
ax.set_ylabel("答對率")
ax.set_xlabel("練習次數（步）")
ax.grid(axis="y", color="#e7e7e7", lw=1)
ax.legend(loc="lower right", frameon=False)
ax.text((mem + found) / 2, 60, "背答案期\n練習題全對，\n新題目還是常錯", ha="center", va="center", fontsize=12, color=MUTED)
ax.annotate(f"第 {mem:,} 步\n練習題全部背起來", xy=(mem, 100), xytext=(mem + 250, 84), fontsize=11, color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
ax.annotate(f"第 {found:,} 步\n沒見過的題目也全對\n＝找到公式", xy=(found, 99), xytext=(found + 300, 70), fontsize=11, color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))

specs = [("背答案的時候（第 {:,} 步）".format(mem), d["spectrum_memorized"]), ("找到公式之後", d["spectrum_end"])]
ymax = 100 * max(max(s) for _, s in specs) * 1.18
for i, (title, s) in enumerate(specs):
    a = fig.add_subplot(gs[1, i])
    vals = [100 * v for v in s]
    a.bar(range(1, len(vals) + 1), vals, width=0.7, color=BLUE)
    a.set_ylim(0, ymax)
    a.set_xlim(0, len(vals) + 1)
    a.set_title(title, fontsize=13, color=INK, loc="left")
    a.set_xlabel("腦中的「節奏」編號")
    if i == 0:
        a.set_ylabel("佔全部的 %")
    else:
        a.set_yticklabels([])
    a.grid(axis="y", color="#e7e7e7", lw=1)
    top = sorted(range(len(vals)), key=lambda k: -vals[k])
    share = sum(vals[k] for k in top[:4])
    a.text(0.98, 0.95, f"最強的 4 個節奏佔 {share:.0f}%", transform=a.transAxes, ha="right", va="top", fontsize=11, color=INK)
fig.text(0.06, -0.01, "下排：把它記數字的方式拆成一個個「節奏」（像把一段聲音拆成不同的音）。背答案時亂成一團；"
         "找到公式後只剩幾個乾淨的音，\n它就是用這幾個節奏在算加法。", fontsize=11, color=MUTED, ha="left")
out = HERE / "results" / f"grokking_p{p}.png"
fig.savefig(out, dpi=170, bbox_inches="tight")
print(out)
