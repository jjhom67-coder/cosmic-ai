#!/usr/bin/env python3
"""
Ready-to-run 4-bit QLoRA training script for google/gemma-4-E2B-it using agy's
exact same 208 short-chain common-thinking examples and 33 unseen held-out test questions.

Requires an NVIDIA GPU with >= 12 GB VRAM (e.g., free Google Colab T4) + bitsandbytes:
  pip install -U transformers>=5.0 peft bitsandbytes accelerate

Usage (on GPU):
  python thinking/train/train_gemma4_e2b_qlora.py --epochs 2
"""

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tasks import check  # noqa: E402
from train_short_chain_agy import SYSTEM, build_short_chain_target  # noqa: E402

MODEL_ID = "google/gemma-4-E2B-it"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def main():
    if not torch.cuda.is_available():
        raise SystemExit(
            "4-bit QLoRA training for Gemma 4 E2B (9.54 GB weights) requires an NVIDIA GPU "
            "(e.g., Google Colab T4). This VM is 2-vCPU / 7.8 GiB RAM without GPU."
        )

    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=16)
    args = ap.parse_args()

    practice = [json.loads(l) for l in open(HERE / "practice.jsonl", encoding="utf-8") if l.strip()]
    heldout = [json.loads(l) for l in open(HERE / "heldout.jsonl", encoding="utf-8") if l.strip()]
    examples = [(p["q"], build_short_chain_target(p)) for p in practice]

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb_cfg, device_map="auto")
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(
        model,
        LoraConfig(r=args.lora_r, lora_alpha=args.lora_r * 2, lora_dropout=0.05, target_modules=TARGETS, task_type="CAUSAL_LM"),
    )

    def make_prompt(q: str):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
        return tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), return_tensors="pt")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    rng = random.Random(42)
    model.train()
    for ep in range(1, args.epochs + 1):
        order = list(range(len(examples)))
        rng.shuffle(order)
        ep_loss = 0.0
        opt.zero_grad()
        for step_i, idx in enumerate(order, 1):
            q, reply = examples[idx]
            p_ids = make_prompt(q)["input_ids"][0]
            a_ids = tok(reply + tok.eos_token, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
            ids = torch.cat([p_ids, a_ids]).unsqueeze(0).to(model.device)
            labels = torch.cat([torch.full_like(p_ids, -100), a_ids]).unsqueeze(0).to(model.device)
            loss = model(input_ids=ids, labels=labels).loss / args.accum
            loss.backward()
            ep_loss += loss.item() * args.accum
            if step_i % args.accum == 0 or step_i == len(order):
                opt.step()
                opt.zero_grad()
        print(f"[Gemma 4 E2B QLoRA] epoch {ep}/{args.epochs} mean_loss={ep_loss/len(order):.4f}", flush=True)

    model.eval()
    by_kind = defaultdict(list)
    rows = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for p in heldout:
            inp = make_prompt(p["q"]).to(model.device)
            out = model.generate(**inp, max_new_tokens=96, do_sample=False, repetition_penalty=1.0)
            rep = tok.decode(out[0][inp["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
            ok = check(p["answer"], rep)
            by_kind[p["kind"]].append(ok)
            rows.append({"id": p["id"], "kind": p["kind"], "q": p["q"], "reply": rep, "ok": ok})

    total_ok = sum(r["ok"] for r in rows)
    summary = {k: f"{sum(v)}/{len(v)}" for k, v in by_kind.items()}
    print(f"[EVAL Gemma 4 E2B QLoRA] heldout {total_ok}/{len(heldout)} ({time.perf_counter()-t0:.1f}s) | {summary}")
    out_path = HERE.parent / "results" / "train_gemma4_e2b_qlora_agy.json"
    out_path.write_text(json.dumps({"model": MODEL_ID, "heldout_correct": total_ok, "heldout_total": len(heldout), "by_kind": summary, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
