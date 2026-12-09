#!/usr/bin/env python3
"""
Turns exam/results/layer_trace_<tag>_v1.json into two {rows, meta} JSON files for the
"迷你模型答題時的 24 道關卡" chart page:

  questions.json  one row per question: answer, verdict, final guess and confidence,
                  and settle_layer (first layer from which the top guess equals the final one)
  layers.json     one row per question x layer: top-3 guesses with confidence,
                  same_as_final, and noise (the guess is a code/symbol fragment, shown as 亂碼)

Usage:
  python exam/build_layer_view_data.py OUT_DIR [--tag qwen05b_baseline]
"""

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERDICT_ZH = {"CORRECT": "答對", "WRONG": "答錯", "TRAP": "答錯", "ABSTAIN": "說不知道"}
NOISE = re.compile(r"[/\\(){}\[\]<>;'\"=*@$^`|↵⇥#%&~]")


def is_noise(tok: str) -> bool:
    return tok in ("␣", "") or bool(NOISE.search(tok)) or not re.search(r"[0-9A-Za-z㐀-鿿]", tok)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir")
    parser.add_argument("--tag", default="qwen05b_baseline")
    args = parser.parse_args()

    src = HERE / "results" / f"layer_trace_{args.tag}_v1.json"
    trace = json.loads(src.read_text(encoding="utf-8"))
    meta = [
        {"label": "build_layer_view_data.py", "value": Path(__file__).read_text(encoding="utf-8"), "type": "code", "lang": "python"},
        {"label": "layer_trace.py", "value": (HERE / "layer_trace.py").read_text(encoding="utf-8"), "type": "code", "lang": "python"},
        {"label": "Input", "value": f"exam/results/{src.name}"},
        {"label": "Model", "value": trace["model"]},
    ]

    q_rows, l_rows = [], []
    for t in trace["traces"]:
        layers = t["layers"]
        final = layers[-1][0][0]
        settle = len(layers)
        for i in range(len(layers) - 1, -1, -1):
            if layers[i][0][0] == final:
                settle = i + 1
            else:
                break
        q_rows.append({
            "id": t["id"],
            "category": t["category"],
            "question": t["question"],
            "answer": t["answer"],
            "key": t["key"],
            "verdict": VERDICT_ZH[t["verdict"]],
            "final_guess": final,
            "final_conf": layers[-1][0][1],
            "final_conf_pct": round(layers[-1][0][1] * 100),
            "settle_layer": settle,
            "num_layers": len(layers),
        })
        for i, top3 in enumerate(layers):
            (g1, p1), (g2, p2), (g3, p3) = top3
            l_rows.append({
                "id": t["id"], "layer": i + 1,
                "guess": g1, "conf": p1, "conf_pct": round(p1 * 100),
                "guess2": g2, "conf2_pct": round(p2 * 100), "guess3": g3, "conf3_pct": round(p3 * 100),
                "same_as_final": g1 == final,
                "noise": is_noise(g1) and g1 != final,
            })

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "questions.json").write_text(json.dumps({"rows": q_rows, "meta": meta}, ensure_ascii=False), encoding="utf-8")
    (out / "layers.json").write_text(json.dumps({"rows": l_rows, "meta": meta}, ensure_ascii=False), encoding="utf-8")
    print(f"{len(q_rows)} questions, {len(l_rows)} layer rows -> {out}")


if __name__ == "__main__":
    main()
