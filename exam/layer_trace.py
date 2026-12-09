#!/usr/bin/env python3
"""
Layer-by-layer trace of the mini model's first answer token for every exam v1 question.

For layers 1..L-1 the hidden state goes through the final norm + lm_head (logit lens);
layer L uses the model's real output logits (HF already normed hidden_states[-1]).

Usage:
  python exam/layer_trace.py [--model Qwen/Qwen2.5-0.5B-Instruct] [--tag qwen05b_baseline]
Writes:
  exam/results/layer_trace_<tag>_v1.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_mini_baseline import chat_text  # noqa: E402
from scorer import load_jsonl  # noqa: E402


def show(tokenizer, token_id):
    s = tokenizer.decode([token_id])
    s = s.replace("\n", "↵").replace("\t", "⇥")
    if not s.strip():
        s = "␣"
    return s.strip()[:14]


def key_answer(key):
    if key["type"] == "number":
        lo, hi = key["ranges"][0]
        return str(lo if lo == hi else f"{lo}～{hi}").replace(".0", "")
    return " + ".join(g[0] for g in key["groups"])


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--tag", default="qwen05b_baseline")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, device_map="cpu")
    model.eval()

    questions = load_jsonl(HERE / "questions_v1.jsonl")
    keys = {k["id"]: k for k in load_jsonl(HERE / "answer_key_v1.jsonl")}
    result = json.loads((HERE / "results" / f"mini_{args.tag}_v1.json").read_text(encoding="utf-8"))
    verdicts = {r["id"]: r for r in result["rows"]}

    traces = []
    for q in questions:
        inputs = tokenizer(chat_text(tokenizer, q["question"]), return_tensors="pt")
        out = model(**inputs, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states
        n_layers = len(hs) - 1
        layers = []
        for layer in range(1, n_layers + 1):
            if layer < n_layers:
                logits = model.lm_head(model.model.norm(hs[layer][:, -1:, :]))[0, 0, :].float()
            else:
                logits = out.logits[0, -1, :].float()
            probs = F.softmax(logits, dim=-1)
            p, idx = torch.topk(probs, 3)
            layers.append([[show(tokenizer, i), round(v, 4)] for v, i in zip(p.tolist(), idx.tolist())])
        traces.append({
            "id": q["id"],
            "category": q["category"],
            "question": q["question"],
            "answer": verdicts[q["id"]]["answer"],
            "verdict": verdicts[q["id"]]["verdict"],
            "key": key_answer(keys[q["id"]]),
            "layers": layers,
        })
        print(f"[{q['id']}] final={layers[-1][0]}")

    out_path = HERE / "results" / f"layer_trace_{args.tag}_v1.json"
    out_path.write_text(json.dumps({"model": args.model, "num_layers": n_layers, "traces": traces},
                                   ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
