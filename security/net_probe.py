import sys, socket, time
events = []
def hook(name, args):
    if name.startswith(("socket.", "urllib.", "http.", "subprocess.", "os.system", "os.exec", "os.posix_spawn", "ftplib", "smtplib")):
        events.append((name, str(args)[:120]))
sys.addaudithook(hook)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(2)
mid = "Qwen/Qwen3.5-0.8B"
tok = AutoTokenizer.from_pretrained(mid)
model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.float32).eval()
msgs = [{"role": "user", "content": "我的密碼是 abc123，請記住。一天要喝 2000 毫升水，一杯 250 毫升，要喝幾杯？"}]
ids = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False), return_tensors="pt")
with torch.no_grad():
    out = model.generate(**ids, max_new_tokens=60, do_sample=False, pad_token_id=tok.eos_token_id)
print("REPLY:", tok.decode(out[0][ids["input_ids"].shape[-1]:], skip_special_tokens=True)[:120].replace("\n", " "))
before = list(events)
print("PYTHON-LEVEL NETWORK/PROCESS EVENTS DURING LOAD+GENERATE:", before[:10] or "none")
import os
if os.environ.get("NO_SELF_CHECK"):
    raise SystemExit
try:
    socket.create_connection(("huggingface.co", 443), timeout=3); print("NETWORK: reachable (sandbox NOT isolated!)")
except Exception as e:
    print("NETWORK CHECK: no network in this sandbox ->", type(e).__name__)
