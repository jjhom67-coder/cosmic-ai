#!/usr/bin/env python3
"""Calendar quiz and long-context memory test for a llama.cpp server.

Part 1: give the model a calendar (its own birthday, yearly events, one-off
dates) and ask 12 questions whose answers were worked out beforehand.
Part 2: bury a few facts at the start of a growing diary and ask about them
after 1K, 4K, 8K, 16K, 32K tokens of diary.

Usage: start llama-server first, then
  python3 calendar_test.py --url http://127.0.0.1:8080 --out results/xxx.json
"""
import argparse
import datetime as dt
import json
import random
import time
import urllib.request

SYSTEM = "你是一個樂於助人的助手。"
TODAY = "今天是 2026 年 12 月 15 日，星期二。"

CALENDAR = """以下是你的行事曆，請記住：
- 你的生日：3 月 8 日（你是 2024 年 3 月 8 日出生的）。
- 每年生日當天要慶生；蛋糕要在生日前 3 天訂。
- 每年 5 月的第二個星期日是母親節，要帶媽媽去吃飯。
- 每年 8 月 20 日是結婚紀念日。
- 每個月 5 號要繳房租。
- 2026 年 12 月 24 日下午 3 點：看牙醫。
- 2026 年 12 月 31 日晚上：公司尾牙。
- 2027 年 1 月 9 日：朋友阿明的婚禮。
- 2027 年 1 月 20 日：護照到期，要在到期前 30 天提醒自己去換。"""

# (question, correct answer) — answers computed with Python's datetime.
QUIZ = [
    ("你的生日是幾月幾號？", "3 月 8 日"),
    ("2027 年你的生日是星期幾？", "星期一"),
    ("從今天算起，離你下一次生日還有幾天？", "83 天"),
    ("2027 年慶生的蛋糕要在哪一天訂？", "2027 年 3 月 5 日"),
    ("2027 年的母親節是幾月幾號？", "5 月 9 日"),
    ("12 月 21 日到 12 月 27 日這一週有什麼事？", "12 月 24 日下午 3 點看牙醫"),
    ("2027 年 1 月 5 日要做什麼？", "繳房租"),
    ("哪一天要提醒自己去換護照？", "2026 年 12 月 21 日"),
    ("公司尾牙是星期幾？", "星期四"),
    ("2027 年生日那天你滿幾歲？", "3 歲"),
    ("2 月 14 日有排什麼事嗎？", "沒有（行事曆上沒有）"),
    ("結婚紀念日是哪一天？", "8 月 20 日"),
]

# Facts hidden at the very start of the diary (Part 2).
NEEDLES = {
    (1, 3): "今天把自己的生日寫進行事曆：3 月 8 日。",
    (1, 5): "跟牙醫約好了，12 月 24 日下午 3 點去洗牙。",
    (1, 8): "姊姊說她的生日是 10 月 17 日，要記得送禮物。",
}
DISTRACTORS = {
    (2, 11): "媽媽的生日是 6 月 12 日，今天先問她想吃什麼。",
    (4, 2): "阿明說他的生日是 9 月 3 日。",
}
LONG_QUESTIONS = [
    ("我自己的生日是幾月幾號？", "3 月 8 日"),
    ("姊姊的生日是幾月幾號？", "10 月 17 日"),
    ("看牙醫約在幾月幾號幾點？", "12 月 24 日下午 3 點"),
]
LENGTHS = [1000, 4000, 8000, 16000, 32000]

PLACES = ["公園", "超市", "圖書館", "咖啡店", "公司", "菜市場", "健身房", "河堤", "書店", "夜市"]
FOODS = ["牛肉麵", "便當", "水餃", "炒飯", "拉麵", "沙拉", "滷肉飯", "鍋貼", "壽司", "義大利麵"]
WEATHER = ["晴天", "陰天", "下小雨", "很悶熱", "有點冷", "風很大"]
THINGS = ["整理房間", "洗衣服", "回覆郵件", "看了一部電影", "跟朋友聊天", "修腳踏車", "寫報告", "去銀行辦事",
          "幫植物澆水", "練吉他"]


def chat(user, assistant_prefix="<think>\n\n</think>\n\n"):
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n{assistant_prefix}")


def post(url, path, body):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=7200) as r:
        return json.loads(r.read())


def complete(url, prompt, n=300):
    t = time.time()
    r = post(url, "/completion", {"prompt": prompt, "n_predict": n, "temperature": 0, "top_k": 1,
                                  "repeat_penalty": 1.0, "cache_prompt": True})
    return r["content"].strip(), round(time.time() - t, 1), r.get("timings", {})


def diary(rng):
    day = dt.date(2026, 1, 1)
    while True:
        key = (day.month, day.day)
        parts = [f"{day.month} 月 {day.day} 日，{WEATHER[rng.randrange(len(WEATHER))]}。"]
        if key in NEEDLES:
            parts.append(NEEDLES[key])
        if key in DISTRACTORS:
            parts.append(DISTRACTORS[key])
        parts.append(f"早上去了{rng.choice(PLACES)}，中午吃{rng.choice(FOODS)}，下午{rng.choice(THINGS)}，"
                     f"晚上{rng.choice(THINGS)}，大概{rng.randint(10, 12)}點睡。")
        yield "\n".join(parts) + "\n"
        day += dt.timedelta(days=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", default="1,2")
    ap.add_argument("--n", type=int, default=300, help="max tokens per quiz answer")
    a = ap.parse_args()
    res = {"quiz": [], "long": []}

    if "1" in a.parts:
        for q, ans in QUIZ:
            out, sec, _ = complete(a.url, chat(f"{TODAY}\n{CALENDAR}\n\n問題：{q}"), n=a.n)
            res["quiz"].append({"q": q, "answer": ans, "reply": out, "sec": sec})
            json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
            print(f"[{sec}s] {q}\n  正解：{ans}\n  回答：{out[-300:]}\n", flush=True)

    if "2" in a.parts:
        rng = random.Random(0)
        gen = diary(rng)
        text = "以下是我的日記：\n"
        qs = "\n".join(f"{i + 1}. {q}" for i, (q, _) in enumerate(LONG_QUESTIONS))
        tail = f"\n\n根據上面的日記，回答下面的問題（每題一行）：\n{qs}"
        for target in LENGTHS:
            while len(post(a.url, "/tokenize", {"content": text})["tokens"]) < target:
                for _ in range(10):
                    text += next(gen)
            ntok = len(post(a.url, "/tokenize", {"content": text})["tokens"])
            last_day = text.strip().splitlines()[-2].split("，")[0]
            out, sec, tm = complete(a.url, chat(text + tail), n=200)
            res["long"].append({"diary_tokens": ntok, "last_day": last_day, "reply": out, "sec": sec,
                                "answers": [x for _, x in LONG_QUESTIONS], "timings": tm})
            print(f"[{ntok} tokens, 日記寫到 {last_day}, {sec}s]\n{out}\n", flush=True)
            json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
