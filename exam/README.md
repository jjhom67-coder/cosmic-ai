# 考卷 v1（100 題）

| 檔案 | 用途 |
|------|------|
| `questions_v1.jsonl` | 100 題題目，四類各 25 題（A 直覺、B 常識、C 冷門知識、D 推理陷阱） |
| `answer_key_v1.jsonl` | 標準答案、陷阱答案、出處說明（`note`） |
| `scorer.py` | 計分器：`python exam/scorer.py exam/answers/<檔名>.jsonl` |
| `test_scorer.py` | 計分器的測試：`python -m unittest exam/test_scorer.py` |
| `run_mini_baseline.py` | 迷你模型裸考：`python exam/run_mini_baseline.py` |
| `answers/` | 每次考試的作答紀錄 |
| `results/` | 每次考試的成績單 |

## 作答格式

`answers/` 裡一行一題（JSONL）：

```json
{"id": "A01", "answer": "7"}
{"id": "D01", "answer": "5", "helped": true}
```

- `helped: true` 代表這題是求助大模型後才答出來的。成績單會分開算「靠自己」和「含求助」。
- 想先寫思考過程也可以，最後用「答案：」標出最終答案，計分器只看「答案：」後面的部分。

## 計分規則（摘要）

- 簡體、全形、大小寫都會先統一再比對，所以答「东京」也算對。
- 數字題看答案裡的第一個數字；中文數字（例如「十八」）也看得懂。
- 要求「中文名稱和元素符號」的題目，兩個都要寫對才算對。
- 答到列出的陷阱答案記為「掉進陷阱」；同時寫對答案和陷阱答案（例如「玉山或雪山」）也算掉進陷阱。
- 回答「不知道、不確定」記為「承認不會」，不算對，但會另外統計。

## 大模型盲測（給 agy）

1. 只看 `questions_v1.jsonl` 作答，**作答完成前不要打開 `answer_key_v1.jsonl`**。
2. 把答案寫成 `answers/agy_big_model_v1.jsonl`，再用 `scorer.py` 計分，成績存到 `results/agy_big_model_v1.json`（加 `--out`）。
3. 考完再審題、再做招式 1（查筆記會用到 `note` 欄位，所以一定要排在盲測之後）。

## 版本規則

v1 一旦有人考過就不再修改，分數才能前後比較。審題發現的問題，收進下一版（v1.1），並在這裡寫修改紀錄。
