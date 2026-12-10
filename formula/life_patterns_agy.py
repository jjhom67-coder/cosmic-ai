#!/usr/bin/env python3
"""
Life-Domain Common Thinking Patterns Experiment (agy's independent run)
----------------------------------------------------------------------
Follows founder's instruction:
  - Drop hard physics formulas (Kepler); start from everyday life problems across diverse domains.
  - Do NOT ask the mini model to blurt out the final answer in one shot.
  - Step 1 (Explore 6 life domains): Ask Qwen2.5-0.5B to first list the thinking steps / key
    factors (NOT the final answer) vs direct answering, to inspect where its thinking breaks
    and extract the COMMON thinking skeleton across totally different life problems.
  - Step 2 (Test on 6 UNSEEN life problems): Compare one-shot answering vs guided by the
    3-step common life-thinking skeleton ("抓目標與限制 -> 同一把尺比較 -> 查隱藏地雷").

Usage:
  python formula/life_patterns_agy.py
Writes:
  formula/results/life_patterns_agy.json
"""

import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent

EXPLORE_PROBLEMS = [
    {
        "id": "L1_購物",
        "domain": "超市比價",
        "question": "超商買飲料，A 牌 600ml 賣 30 元，B 牌 1000ml 賣 45 元，哪一瓶比較划算？",
        "reference_core": "換成同單位（每 100ml）：A 牌 5 元、B 牌 4.5 元，B 牌較划算（前提是喝得完）。",
    },
    {
        "id": "L2_廚房",
        "domain": "時間排程",
        "question": "煮泡麵要 7 分鐘、煎蛋要 3 分鐘。如果只有一個瓦斯爐最快幾分鐘做好？如果有兩個瓦斯爐呢？",
        "reference_core": "一個爐子只能排隊相加（7+3=10 分鐘）；兩個爐子可同時開火取較長的那個（7 分鐘）。",
    },
    {
        "id": "L3_排錯",
        "domain": "家電故障",
        "question": "回家按冷氣遙控器完全沒反應，在叫修花錢之前，第一步最該先檢查什麼？",
        "reference_core": "先從最便宜最容易排除的源頭查：冷氣電源/插頭有沒有電、遙控器電池有沒有電，或直接按機身開關測試。",
    },
    {
        "id": "L4_交通",
        "domain": "出門決策",
        "question": "離火車開車只剩 25 分鐘，走路要 20 分鐘（免費），叫計程車等車加車程共 13 分鐘（150 元），現在外面下大雨，怎麼選？",
        "reference_core": "目標是趕上火車；下雨走路會變慢且淋濕風險高（可能超過 25 分鐘趕不上），花 150 元搭計程車保底最穩。",
    },
    {
        "id": "L5_冰箱",
        "domain": "資源優先序",
        "question": "冰箱裡牛奶明天到期、青菜三天後到期、冷凍水餃一個月後到期，今晚只能吃一樣，先吃哪個？",
        "reference_core": "按最快過期（最急迫損失）排序：先喝明天到期的牛奶。",
    },
    {
        "id": "L6_人際",
        "domain": "風險判斷",
        "question": "認識一週的網友說急需 5000 元，保證明天還 6000 元，該借嗎？",
        "reference_core": "不該借。認識時間極短且承諾不合理的高額回報（一天 20%），高度符合詐騙特徵，最壞情況是 5000 元全賠。",
    },
]

UNSEEN_PROBLEMS = [
    {
        "id": "U1_換匯",
        "domain": "日常金錢",
        "question": "買同款耳機，甲店賣 1000 元但免運，乙店賣 920 元但運費 120 元，哪一家總共比較便宜？",
        "reference_core": "統一算總價：甲店 1000 元、乙店 920+120=1040 元，甲店比較便宜。",
    },
    {
        "id": "U2_工作",
        "domain": "任務排序",
        "question": "現在下午 4 點，你有兩件事：A 報告 5 點要交（需要 40 分鐘），B 簡報後天要交（需要 2 小時）。先做哪一個？",
        "reference_core": "按截止時間急迫度排序：A 報告 5 點截止且剩 60 分鐘剛好做得完，必須先做 A。",
    },
    {
        "id": "U3_手機",
        "domain": "故障排查",
        "question": "手機插上充電線卻沒在充電，送修前最該先做哪兩個免費檢查？",
        "reference_core": "交叉測試排除源頭：換一條線/充電頭、換一個插座，順便檢查充電孔有沒有灰塵異物。",
    },
    {
        "id": "U4_洗衣",
        "domain": "時間排程",
        "question": "洗衣機洗衣服要 40 分鐘（不用顧），掃地拖地要 25 分鐘，兩件事全部做完最快需要幾分鐘？",
        "reference_core": "洗衣服期間可同時掃地拖地，兩件事平行做，取較長時間 40 分鐘即可完成。",
    },
    {
        "id": "U5_租屋",
        "domain": "生活取捨",
        "question": "兩間套房：A 房月租 8000 元但每天通勤來回花 2 小時，B 房月租 9500 元但走路 5 分鐘上班。每個月多花 1500 元大概換回多少通勤時間？",
        "reference_core": "以一個月上班約 20～22 天算，每天省約 1.8 小時，一個月省下約 36～40 小時。",
    },
    {
        "id": "U6_防詐",
        "domain": "風險判斷",
        "question": "收到簡訊說「你的包裹地址錯誤，請點這個陌生網址輸入信用卡號補繳 15 元運費」，該點嗎？",
        "reference_core": "不要點。雖然金額只有 15 元看起來很小，但要求在陌生網址輸入信用卡號是典型釣魚詐騙，最壞情況是卡被盜刷。",
    },
]

COMMON_SKELETON_PROMPT = """先不要一口氣亂猜答案！請嚴格照下面 3 個共通思考步驟，一步一步寫清楚再給結論：
【步驟 1 抓目標與限制】：這題想達成什麼？有哪些限制條件（錢、時間、數量）？
【步驟 2 用同一把尺比】：把選項換成同一個單位（例如總價、每單位價格、總分鐘數、急迫順序）來比較。
【步驟 3 檢查隱藏地雷】：有沒有很容易忽略的條件或最壞風險？
【最終結論】：用一句話給出清楚答案。"""


@torch.no_grad()
def ask_model(model, tokenizer, system_prompt: str, user_prompt: str, max_new_tokens: int = 160):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt")
    t0 = time.perf_counter()
    ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=1.0,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=tokenizer.eos_token_id,
    )
    ms = round((time.perf_counter() - t0) * 1000)
    out = tokenizer.decode(ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
    return out, ms


def main():
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    torch.manual_seed(0)
    print(f"Loading {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, device_map="cpu")
    model.eval()

    results = {"model": model_id, "explore": [], "unseen": []}

    print("\n=== Phase 1: Explore 6 Life Domains (Direct vs Think-First Outline) ===")
    for p in EXPLORE_PROBLEMS:
        direct_out, direct_ms = ask_model(
            model, tokenizer,
            "你是一個簡潔的助手，請直接回答問題。",
            p["question"],
            max_new_tokens=96,
        )
        outline_out, outline_ms = ask_model(
            model, tokenizer,
            "你是一個冷靜的思考教練。絕對不要直接給最終答案，只列出解決這題最關鍵的 2 到 3 個思考步驟。",
            f"題目：{p['question']}\n請不要給答案，只列出「應該怎麼一步一步想」：",
            max_new_tokens=120,
        )
        results["explore"].append({
            **p,
            "direct_answer": direct_out,
            "direct_ms": direct_ms,
            "thinking_outline": outline_out,
            "outline_ms": outline_ms,
        })
        print(f"\n[{p['id']}] {p['question']}")
        print(f"  Direct ({direct_ms}ms): {direct_out[:90]!r}")
        print(f"  Outline({outline_ms}ms): {outline_out[:90]!r}")

    print("\n=== Phase 2: 6 Unseen Life Problems (Direct vs 3-Step Common Skeleton) ===")
    for p in UNSEEN_PROBLEMS:
        direct_out, direct_ms = ask_model(
            model, tokenizer,
            "你是一個簡潔的助手，請直接回答問題。",
            p["question"],
            max_new_tokens=96,
        )
        guided_out, guided_ms = ask_model(
            model, tokenizer,
            COMMON_SKELETON_PROMPT,
            p["question"],
            max_new_tokens=180,
        )
        results["unseen"].append({
            **p,
            "direct_answer": direct_out,
            "direct_ms": direct_ms,
            "guided_answer": guided_out,
            "guided_ms": guided_ms,
        })
        print(f"\n[{p['id']}] {p['question']}")
        print(f"  Direct ({direct_ms}ms): {direct_out[:90]!r}")
        print(f"  Guided ({guided_ms}ms): {guided_out[:120]!r}")

    out_path = HERE / "results" / "life_patterns_agy.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
