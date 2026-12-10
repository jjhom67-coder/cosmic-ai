# Qwen3.5-0.8B 後門檢查（2026-12-10）

問題：最新版 Qwen 小模型（`Qwen/Qwen3.5-0.8B`）會不會偷偷把資料傳到網路上？

結論：**沒有發現**。在我們的使用方式下（transformers 內建程式碼、離線執行），模型載入和回答過程中沒有任何對外網路連線。

## 檢查方法與結果

1. **官方檔案清單**（HuggingFace API）：只有 safetensors 權重、JSON 設定、詞彙表、對話範本（jinja）、授權和說明。沒有 `.py`，也沒有 `.bin`、`.pkl`、`.pt` 這類能夾帶程式的格式。
2. **設定檔與對話範本**：`config.json`、`tokenizer_config.json`、`chat_template.jinja`、兩個 preprocessor 設定、權重索引裡，都沒有網址，也沒有 `auto_map`、`trust_remote_code` 這類要求執行自訂程式的設定。`tokenizer.json` 裡的 `socket`、`subprocess` 是詞彙表的字詞（例如 `"Ġsocket": 7335`），不是程式。
3. **權重檔格式**：safetensors 標頭有 488 個項目，全部只有 dtype、shape、data_offsets（F32、BF16），沒有中繼資料。這個格式只存數字，不能執行。
4. **斷網＋監聽實測**（`security/net_probe.py`，題目裡故意放一組假密碼）：
   - 用 `unshare -rn` 建立完全沒有網路的環境：模型照常載入並正確回答（2000 ÷ 250 = 8 杯）。
   - 用 Python audit hook 記錄連網和開子程序的動作：只有一次 `/sbin/ldconfig -p`（Python 的 `ctypes.util.find_library` 在本機找程式庫），沒有網路動作。
   - 用 `strace -e trace=network` 記錄系統呼叫：只有兩次 `AF_UNIX` 連到本機的 `/var/run/nscd/socket`（C 函式庫查使用者名稱快取；該服務不存在，回 ENOENT）。沒有任何 `AF_INET` 或 `AF_INET6` 的對外 socket。

## 範圍與限制

- 只檢查了這個模型的檔案，以及「transformers 內建程式碼、`HF_HUB_OFFLINE=1`」這種執行方式。換成第三方 App、`trust_remote_code=True` 或其他倉庫的程式碼，要另外檢查。
- 下載模型時，`huggingface_hub` 會連到 HuggingFace（這是下載工具的行為，不是模型）。下載完用 `HF_HUB_OFFLINE=1` 就完全離線。
- 訓練時埋進去、看到特定暗號就輸出特定內容的「行為後門」，無法靠檢查檔案完全排除。但模型只會輸出文字，不能自己連網；風險在於把它接上能執行程式或上網的工具時，自動執行它的輸出。建議不要沒審查就自動執行模型產生的指令。
