#!/usr/bin/env python3
"""
agy's Short-Chain Common-Thinking LoRA Training (head-to-head vs Claude's pure STaR)
------------------------------------------------------------------------------------
Uses the EXACT SAME base model (Qwen/Qwen2.5-0.5B-Instruct), EXACT SAME practice
questions (thinking/train/practice.jsonl, 208 problems), EXACT SAME system prompt
("你是一個樂於助人的助手。"), and EXACT SAME unseen held-out evaluation
(thinking/train/heldout.jsonl, 33 problems + thinking/everyday_questions.json, 24 problems)
as Claude's thinking/train/self_train.py.

Key difference in training philosophy:
  - Claude (self_train.py): Pure STaR — model samples blind attempts, keeps only
    those that happen to be right. (Zero supervision, but cold-starts at 0 on hard types.)
  - agy (train_short_chain_agy.py): Trains LoRA on concise, zero-fluff 3-line
    "common winning path" demonstrations (關係 -> 計算 -> 答案) synthesized directly
    from practice.jsonl structure — targeting the exact failure modes we found in
    Round 11 (wordy truncation, sign/comparison flips, and missing 2-step turns).

Evaluated with ZERO hints on unseen contexts (heldout.jsonl + everyday_questions.json).

Usage:
  python thinking/train/train_short_chain_agy.py [--epochs 2] [--lr 3e-4]
Writes:
  thinking/results/train_short_chain_agy.json
  thinking/train/runs/agy_short_chain/adapter/  (ignored by git)
"""

import argparse
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tasks import check, fmt_time  # noqa: E402

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
SYSTEM = "你是一個樂於助人的助手。"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def extract_nums(q: str):
    return [int(x) for x in re.findall(r"\d+", q)]


def build_short_chain_target(p: dict) -> str:
    """
    Synthesize a concise, zero-fluff 3-line reasoning chain (關係 -> 計算 -> 答案)
    purely from the practice question & its verified answer.
    """
    kind = p["kind"]
    q = p["q"]
    ans = p["answer"]
    nums = extract_nums(q)

    if kind == "scale":
        a, total, c = nums[0], nums[1], nums[2]
        per = total // a
        val = ans["value"]
        return f"關係：先算 1 人份再乘目標人數\n計算：{total} ÷ {a} = {per}，{per} × {c} = {val}\n答案：{val}"

    if kind == "ceil":
        cap, total = nums[0], nums[1]
        q_div, rem = divmod(total, cap)
        val = ans["value"]
        return f"關係：總數除以每次容量，有餘數不能算半次要無條件進位\n計算：{total} ÷ {cap} = {q_div} 餘 {rem}，進位成 {val}\n答案：{val}"

    if kind == "paint":
        faces, each, cover = nums[0], nums[1], nums[2]
        area = faces * each
        q_div, rem = divmod(area, cover)
        val = ans["value"]
        return f"關係：先算總面積，再除以每罐面積，有餘數要多買 1 罐\n計算：{faces} × {each} = {area}，{area} ÷ {cover} = {q_div} 餘 {rem}，進位成 {val}\n答案：{val}"

    if kind == "budget":
        money, p1, p2 = nums[0], nums[1], nums[2]
        tot = p1 + p2
        val = ans["value"]
        if money >= tot:
            return f"關係：先算總價再跟手上的錢比\n計算：{p1} + {p2} = {tot}，{money} - {tot} = {val}（夠買，剩 {val} 元）\n答案：{val}"
        return f"關係：先算總價再跟手上的錢比\n計算：{p1} + {p2} = {tot}，{tot} - {money} = {val}（不夠，還差 {val} 元）\n答案：{val}"

    if kind == "clock_add":
        m_start = re.search(r"晚上\s*(\d+)\s*點(?:\s*(\d+)\s*分)?", q)
        m_dur = re.search(r"進行\s*(\d+)\s*小時\s*(\d+)\s*分鐘", q)
        h, m = int(m_start.group(1)), int(m_start.group(2) or 0)
        dh, dm = int(m_dur.group(1)), int(m_dur.group(2))
        eh, em = ans["value"]
        return f"關係：開始時間加上經過的小時與分鐘（滿 60 分進 1 小時）\n計算：{h} 點 {m} 分 + {dh} 小時 {dm} 分 = 晚上 {fmt_time(eh, em)}\n答案：{fmt_time(eh, em)}"

    if kind == "clock_back":
        m_arr = re.search(r"早上\s*(\d+)\s*點(?:\s*(\d+)\s*分)?", q)
        H, M = int(m_arr.group(1)), int(m_arr.group(2) or 0)
        a, b = nums[-2], nums[-1]
        tot_min = a + b
        sh, sm = ans["value"]
        return f"關係：先把路上與準備時間相加，再從到達時間往回扣\n計算：共需 {a} + {b} = {tot_min} 分鐘，{fmt_time(H, M)} 往前扣 {tot_min} 分 = {fmt_time(sh, sm)}\n答案：{fmt_time(sh, sm)}"

    if kind == "clock_back_easy":
        H, a = nums[0], nums[1]
        sh, sm = ans["value"]
        return f"關係：從到達時間往回扣路上時間\n計算：{H} 點往前扣 {a} 分鐘 = {fmt_time(sh, sm)}\n答案：{fmt_time(sh, sm)}"

    if kind in ("promo", "promo_easy"):
        p, k = nums[0], nums[1]
        if "買一送一" in q:
            n = 1
        elif "買二送一" in q:
            n = 2
        else:
            n = 3
        group = n + 1
        sets = k // group
        pay_cnt = sets * n
        val = ans["value"]
        return f"關係：買 {n} 送 1 等於每 {group} 個只需付 {n} 個的錢\n計算：{k} ÷ {group} = {sets} 組，需付 {sets} × {n} = {pay_cnt} 個，{pay_cnt} × {p} = {val}\n答案：{val}"

    if kind == "split":
        n, total, n_drink, d = nums[0], nums[1], nums[2], nums[3]
        drink_tot = n_drink * d
        food_tot = total - drink_tot
        val = ans["value"]
        return f"關係：先從總價扣掉所有飲料錢，剩下的餐點再由 {n} 人平分\n計算：飲料 {n_drink} × {d} = {drink_tot}，餐點 {total} - {drink_tot} = {food_tot}，{food_tot} ÷ {n} = {val}\n答案：{val}"

    if kind in ("sleep", "sleep_easy"):
        h1, h2 = nums[0], nums[1]
        before_mid = 12 - h1
        val = ans["value"]
        return f"關係：跨午夜要拆成「睡前到 12 點」加「12 點到起床」\n計算：(12 - {h1}) + {h2} = {before_mid} + {h2} = {val} 小時\n答案：{val}"

    if kind == "trip":
        dist, v, r = nums[0], nums[1], nums[2]
        hrs = dist // v
        drive_min = hrs * 60
        val = ans["value"]
        return f"關係：距離除以時速換成分鐘，再加上休息時間\n計算：{dist} ÷ {v} = {hrs} 小時 = {drive_min} 分鐘，{drive_min} + {r} = {val} 分鐘\n答案：{val}"

    if kind == "unit":
        total, each = nums[0], nums[1]
        val = ans["value"]
        return f"關係：總量除以每次用量\n計算：{total} ÷ {each} = {val}\n答案：{val}"

    raise ValueError(f"Unknown kind: {kind}")


def prompt_ids(tok, q: str):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
    return tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), return_tensors="pt")


@torch.no_grad()
def greedy_answer(model, tok, q: str, max_new: int = 96) -> str:
    ids = prompt_ids(tok, q)
    out = model.generate(
        **ids,
        max_new_tokens=max_new,
        do_sample=False,
        repetition_penalty=1.0,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=tok.eos_token_id,
    )
    return tok.decode(out[0][ids["input_ids"].shape[-1]:], skip_special_tokens=True).strip()


def evaluate_heldout(label, model, tok, heldout, max_new=96):
    model.eval()
    t0 = time.perf_counter()
    h_rows = []
    by_kind = defaultdict(list)
    for i, p in enumerate(heldout, 1):
        rep = greedy_answer(model, tok, p["q"], max_new=max_new)
        ok = check(p["answer"], rep)
        by_kind[p["kind"]].append(ok)
        h_rows.append({"id": p["id"], "kind": p["kind"], "q": p["q"], "reply": rep, "ok": ok})
        if i % 11 == 0 or i == len(heldout):
            print(f"  [{label}] {i}/{len(heldout)} ({time.perf_counter()-t0:.0f}s)", flush=True)

    total_ok = sum(r["ok"] for r in h_rows)
    summary = {k: f"{sum(v)}/{len(v)}" for k, v in by_kind.items()}
    sec = round(time.perf_counter() - t0, 1)
    print(f"[EVAL {label}] heldout {total_ok}/{len(heldout)} ({sec}s) | {summary}", flush=True)
    return {
        "label": label,
        "heldout_correct": total_ok,
        "heldout_total": len(heldout),
        "by_kind": summary,
        "eval_seconds": sec,
        "heldout_rows": h_rows,
    }


def evaluate_everyday(label, model, tok, everyday, max_new=96):
    model.eval()
    t0 = time.perf_counter()
    e_rows = []
    for i, q in enumerate(everyday, 1):
        rep = greedy_answer(model, tok, q["q"], max_new=max_new)
        e_rows.append({"id": q["id"], "domain": q["domain"], "q": q["q"], "reply": rep})
        if i % 8 == 0 or i == len(everyday):
            print(f"  [{label} everyday] {i}/{len(everyday)} ({time.perf_counter()-t0:.0f}s)", flush=True)
    return {"label": label, "eval_seconds": round(time.perf_counter() - t0, 1), "everyday_rows": e_rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["train", "eval_before", "eval_after", "eval_everyday", "all"])
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--end-idx", type=int, default=208)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    torch.manual_seed(0)
    torch.set_num_threads(args.threads)

    practice = [json.loads(l) for l in open(HERE / "practice.jsonl", encoding="utf-8") if l.strip()]
    heldout = [json.loads(l) for l in open(HERE / "heldout.jsonl", encoding="utf-8") if l.strip()]
    everyday = json.loads((HERE.parent / "everyday_questions.json").read_text(encoding="utf-8"))

    run_dir = HERE / "runs" / "agy_short_chain"
    run_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = run_dir / "adapter"
    tok = AutoTokenizer.from_pretrained(BASE)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    if args.stage in ("train", "all"):
        examples = []
        for p in practice:
            tgt = build_short_chain_target(p)
            assert check(p["answer"], tgt), f"Target failed check for {p['id']}: {tgt}"
            examples.append((p["q"], tgt))
        print(f"Verified {len(examples)} short-chain training targets.", flush=True)

        base_model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
        if args.resume and (adapter_dir / "adapter_config.json").exists():
            from peft import PeftModel
            model = PeftModel.from_pretrained(base_model, adapter_dir, is_trainable=True)
            print(f"Resumed trainable LoRA from {adapter_dir}", flush=True)
        else:
            lora_cfg = LoraConfig(
                r=args.lora_r, lora_alpha=args.lora_r * 2, lora_dropout=0.05,
                target_modules=TARGETS, task_type="CAUSAL_LM",
            )
            model = get_peft_model(base_model, lora_cfg)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_p = sum(p.numel() for p in model.parameters())
        print(f"LoRA trainable: {trainable:,} / {total_p:,} ({trainable/total_p:.2%})", flush=True)

        # Deterministic shuffled order across all 208 examples, then take [start_idx:end_idx]
        order = list(range(len(examples)))
        random.Random(42).shuffle(order)
        chunk = order[args.start_idx : min(args.end_idx, len(order))]
        print(f"Training chunk [{args.start_idx}:{args.end_idx}] -> {len(chunk)} examples", flush=True)

        model.train()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
        train_log = []
        if args.resume and (run_dir / "train_log.json").exists():
            train_log = json.loads((run_dir / "train_log.json").read_text(encoding="utf-8")).get("train_log", [])
        t_train0 = time.perf_counter()
        for ep in range(1, args.epochs + 1):
            ep_loss = 0.0
            opt.zero_grad()
            for step_i, idx in enumerate(chunk, 1):
                q, reply = examples[idx]
                p_ids = prompt_ids(tok, q)["input_ids"][0]
                a_ids = tok(reply + tok.eos_token, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
                ids = torch.cat([p_ids, a_ids]).unsqueeze(0)
                labels = torch.cat([torch.full_like(p_ids, -100), a_ids]).unsqueeze(0)
                loss = model(input_ids=ids, labels=labels).loss / args.accum
                loss.backward()
                ep_loss += loss.item() * args.accum
                if step_i % args.accum == 0 or step_i == len(chunk):
                    opt.step()
                    opt.zero_grad()
                if step_i % 26 == 0 or step_i == len(chunk):
                    print(f"  chunk [{args.start_idx}:{args.end_idx}] {step_i}/{len(chunk)} avg_loss={ep_loss/step_i:.3f} ({time.perf_counter()-t_train0:.0f}s)", flush=True)
            train_log.append({
                "chunk": f"{args.start_idx}:{args.end_idx}",
                "mean_loss": round(ep_loss / len(chunk), 4),
                "elapsed_sec": round(time.perf_counter() - t_train0, 1),
            })
        model.save_pretrained(adapter_dir)
        (run_dir / "train_log.json").write_text(json.dumps({"args": vars(args), "trainable_params": trainable, "train_examples": len(examples), "train_log": train_log}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved adapter to {adapter_dir}", flush=True)

    if args.stage in ("eval_before", "all"):
        base_model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
        res = evaluate_heldout("before_base", base_model, tok, heldout, max_new=96)
        (run_dir / "eval_before.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.stage in ("eval_after", "all"):
        from peft import PeftModel
        base_model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
        merged = PeftModel.from_pretrained(base_model, adapter_dir).merge_and_unload()
        res = evaluate_heldout("after_agy_short_chain", merged, tok, heldout, max_new=96)
        (run_dir / "eval_after.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.stage in ("eval_everyday", "all"):
        from peft import PeftModel
        base_model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
        merged = PeftModel.from_pretrained(base_model, adapter_dir).merge_and_unload()
        res = evaluate_everyday("after_agy_short_chain", merged, tok, everyday, max_new=96)
        (run_dir / "eval_everyday.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    # Combine into final committed JSON if train + before + after exist
    if all((run_dir / f).exists() for f in ("train_log.json", "eval_before.json", "eval_after.json")):
        combined = {
            "model": BASE,
            "method": "agy_short_chain_lora",
            **json.loads((run_dir / "train_log.json").read_text(encoding="utf-8")),
            "before": json.loads((run_dir / "eval_before.json").read_text(encoding="utf-8")),
            "after": json.loads((run_dir / "eval_after.json").read_text(encoding="utf-8")),
        }
        if (run_dir / "eval_everyday.json").exists():
            combined["everyday_after"] = json.loads((run_dir / "eval_everyday.json").read_text(encoding="utf-8"))
        out_path = HERE.parent / "results" / "train_short_chain_agy.json"
        out_path.write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Combined report saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
