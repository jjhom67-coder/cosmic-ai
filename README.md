# Brain-Inspired AI Layer Decomposition & Vertical Integration Lab

本實驗室驗證如何透過比對「高階大模型（System 2 / 前額葉皮質）」與「迷你開源模型（System 1 / 低階皮質）」在 4 種認知難度上的逐層內部表徵，設計**垂直整合（Vertical Integration）**與**水平平行化（Horizontal Layer Parallelism）**架構。

## 檔案說明

- `compare_and_analyze.py`：在 4 類共 8 題診斷題組上，對迷你開源模型（預設 `Qwen/Qwen2.5-0.5B-Instruct`，24 層 / 494M 參數）執行：
  1. 輸出結果與大模型參考答案比對
  2. 逐層 Logit Lens（每層 Top-1 預測、機率、Shannon Entropy）
  3. 相鄰層餘弦相似度與相對變化量 $\|\Delta h_l\|_2 / \|h_{l-1}\|_2$
  4. 中間連續層成對平行化（Serial vs. Parallel）的 KL 散度與 Top-1 保留率測試
- `summarize_results.py`：彙整逐層指標與收斂深度。
- `vertical_router_prototype.py`：三層垂直路由原型（Tier 0 早退 / Tier 1 外掛知識庫 / Tier 2 升級大模型）。
- `test_kb_injection.py`：實測當迷你模型觸發 Tier 1 外部知識庫讀取並注入上下文後，準確率與熵值的變化。

## 執行方式

```bash
.venv/bin/python compare_and_analyze.py --model Qwen/Qwen2.5-0.5B-Instruct
.venv/bin/python summarize_results.py results_qwen05b.json
.venv/bin/python vertical_router_prototype.py
.venv/bin/python test_kb_injection.py
```
