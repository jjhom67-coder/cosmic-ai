#!/usr/bin/env python3
"""
Self-training (rejection-sampling fine-tuning, a.k.a. STaR without hints):

  for each round:
    1. the current model answers every practice problem k times (plain question, no hints)
    2. code marks each attempt right / wrong (the model never sees an answer or a worked solution)
    3. keep the attempts that were right (at most 2 per problem)
    4. train a LoRA adapter, starting again from the base model, on all kept attempts so far

Before and after, the model answers the held-out problems and the 24 everyday questions with
the plain question only (greedy), so the comparison involves no hints at all.

Usage:
  python thinking/train/self_train.py --rounds 2 --k 6
Outputs in thinking/train/runs/<tag>/ (resumes stage by stage if rerun).
"""

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tasks import check  # noqa: E402

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
SYSTEM = "你是一個樂於助人的助手。"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def log(run, msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(run / "log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def prompt_ids(tok, q):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
    return tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), return_tensors="pt")


def load_model(adapter=None):
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload()
    return model.eval()


@torch.no_grad()
def answer(model, tok, q, k=1, max_new=200):
    ids = prompt_ids(tok, q)
    kw = dict(max_new_tokens=max_new, repetition_penalty=1.0, pad_token_id=tok.eos_token_id)
    if k > 1:
        kw.update(do_sample=True, temperature=0.7, top_p=0.8, top_k=20, num_return_sequences=k)
    else:
        kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
    out = model.generate(**ids, **kw)
    return [tok.decode(o[ids["input_ids"].shape[-1]:], skip_special_tokens=True).strip() for o in out]


def evaluate(run, name, model, tok, heldout, everyday):
    path = run / f"eval_{name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for p in heldout:
        r = answer(model, tok, p["q"])[0]
        rows.append({"set": "heldout", "id": p["id"], "kind": p["kind"], "q": p["q"], "reply": r, "ok": check(p["answer"], r)})
    for q in everyday:
        rows.append({"set": "everyday", "id": q["id"], "q": q["q"], "reply": answer(model, tok, q["q"])[0]})
    by = defaultdict(list)
    for r in rows:
        if r["set"] == "heldout":
            by[r["kind"]].append(r["ok"])
    summary = {k: f"{sum(v)}/{len(v)}" for k, v in by.items()}
    total = sum(r["ok"] for r in rows if r["set"] == "heldout")
    out = {"name": name, "heldout_correct": total, "heldout_total": len(heldout), "by_kind": summary, "rows": rows}
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    log(run, f"eval {name}: held-out {total}/{len(heldout)}  {summary}")
    return out


def sample_round(run, r, model, tok, practice, k):
    path = run / f"samples_r{r}.jsonl"
    rows = [json.loads(l) for l in open(path, encoding="utf-8")] if path.exists() else []
    done = {rec["id"] for rec in rows}
    with open(path, "a", encoding="utf-8") as f:
        for i, p in enumerate(practice):
            if p["id"] in done:
                continue
            reps = answer(model, tok, p["q"], k=k)
            oks = [check(p["answer"], x) for x in reps]
            rec = {"id": p["id"], "kind": p["kind"], "q": p["q"], "replies": reps, "ok": oks}
            rows.append(rec)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if (i + 1) % 20 == 0:
                log(run, f"round {r} sampling {i + 1}/{len(practice)}")
    per = defaultdict(lambda: [0, 0])
    for rec in rows:
        per[rec["kind"]][0] += sum(rec["ok"])
        per[rec["kind"]][1] += len(rec["ok"])
    log(run, f"round {r} attempts right: " + "  ".join(f"{k} {a}/{b}" for k, (a, b) in per.items()))
    return rows


def train_adapter(run, r, tok, examples, epochs, lr, accum):
    out_dir = run / f"adapter_r{r}"
    if (out_dir / "adapter_config.json").exists():
        return out_dir
    from peft import LoraConfig, get_peft_model
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=TARGETS,
                                             task_type="CAUSAL_LM"))
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    rng = random.Random(r)
    steps, t0 = 0, time.time()
    for ep in range(epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        total = 0.0
        for n, idx in enumerate(order, 1):
            q, reply = examples[idx]
            p = prompt_ids(tok, q)["input_ids"][0]
            a = tok(reply + tok.eos_token, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
            ids = torch.cat([p, a]).unsqueeze(0)
            labels = torch.cat([torch.full_like(p, -100), a]).unsqueeze(0)
            loss = model(input_ids=ids, labels=labels).loss / accum
            loss.backward()
            total += loss.item() * accum
            if n % accum == 0 or n == len(order):
                opt.step()
                opt.zero_grad()
                steps += 1
        log(run, f"round {r} train epoch {ep + 1}/{epochs}: {len(examples)} examples, mean loss {total / len(order):.3f}, "
                 f"{time.time() - t0:.0f}s")
    model.save_pretrained(out_dir)
    return out_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="star_v1")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--keep", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    run = HERE / "runs" / args.tag
    run.mkdir(parents=True, exist_ok=True)
    (run / "args.json").write_text(json.dumps(vars(args), ensure_ascii=False), encoding="utf-8")

    tok = AutoTokenizer.from_pretrained(BASE)
    practice = [json.loads(l) for l in open(HERE / "practice.jsonl", encoding="utf-8")]
    heldout = [json.loads(l) for l in open(HERE / "heldout.jsonl", encoding="utf-8")]
    everyday = json.loads((HERE.parent / "everyday_questions.json").read_text(encoding="utf-8"))

    base = load_model()
    evaluate(run, "base", base, tok, heldout, everyday)

    kept, seen = [], set()
    adapter, model = None, base
    for r in range(1, args.rounds + 1):
        rows = sample_round(run, r, model, tok, practice, args.k)
        new = 0
        for rec in rows:
            got = 0
            for reply, ok in zip(rec["replies"], rec["ok"]):
                if ok and got < args.keep and reply not in seen:
                    kept.append((rec["q"], reply))
                    seen.add(reply)
                    got += 1
                    new += 1
        solved = Counter(rec["kind"] for rec in rows if any(rec["ok"]))
        log(run, f"round {r}: kept {new} new right attempts (total {len(kept)}); problems solved at least once: {dict(solved)}")
        (run / f"kept_r{r}.json").write_text(json.dumps(kept, ensure_ascii=False, indent=0), encoding="utf-8")
        adapter = train_adapter(run, r, tok, kept, args.epochs, args.lr, args.accum)
        del model
        model = load_model(adapter)
        evaluate(run, f"r{r}", model, tok, heldout, everyday)
    log(run, "done")


if __name__ == "__main__":
    main()
