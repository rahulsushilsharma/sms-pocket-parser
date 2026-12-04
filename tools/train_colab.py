# Fallback-model LoRA training for Google Colab (GPU runtime, e.g. L4). Paste cell by cell, or run whole.
# Upload a .tgz of out/ft/{train,eval_dev,eval_test}.jsonl (masked/synthetic only, from tools/build_sets.py)
# into the Colab Files panel first. Never upload real SMS or out/gold.jsonl.
# Result (2026-11-19, 2181 masked rows, r16, 3 epochs): masked test 88.7% exact bf16, 87.3% int4 MNN.

# %% data
import glob, json, tarfile
src = (glob.glob("/content/*.tgz") or glob.glob("/content/**/*.tgz", recursive=True))[0]
tarfile.open(src).extractall("/content/data")
load = lambda n: [json.loads(l) for l in open(f"/content/data/{n}.jsonl")]
train, dev, test = load("train"), load("eval_dev"), load("eval_test")
print(src, len(train), len(dev), len(test))

# %% model, prompt, scoring (keep INSTR/norm/snap in sync with tools/ft_eval.py)
import difflib, gc, random, re, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "taobao-mnn/MNN-Pocket-0.3B"
tok = AutoTokenizer.from_pretrained(BASE); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
FIELDS = ["kind", "amount", "direction", "bank", "last4", "merchant"]  # scored; target JSON uses these too
INSTR = "Extract this bank SMS as JSON with kind, amount, direction, bank, last4, merchant."

def prompt(body):
    return tok.apply_chat_template([{"role": "user", "content": f"{INSTR}\nSMS: {body[:600]}"}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)

def target(lab):  # compact: nulls omitted, DROP is just {"kind":"DROP"}; phone decode time is ~70% of latency
    return json.dumps({f: lab.get(f) for f in FIELDS if lab.get(f) is not None}, separators=(",", ":")) + tok.eos_token

def norm_merchant(s):
    if not s: return None
    s = re.sub(r"[^a-z0-9@.\- ]", " ", s.lower().replace("*", " "))
    return " ".join(t for t in s.split() if not re.search(r"\d{4,}", t)).strip(" .-") or None

def norm_amount(a):
    if a in (None, "", "null"): return None
    try: return round(float(str(a).replace(",", "")), 2)
    except ValueError: return "BAD"

def norm(p):
    kind = str(p.get("kind") or "").upper().strip()
    if kind in ("", "NONE", "DROP", "NULL"): return {f: None for f in FIELDS} | {"kind": "DROP"}
    bank = p.get("bank"); bank = str(bank).upper().replace("BANK", "").split()[0] if bank and str(bank).upper().replace("BANK", "").strip() else None
    return {"kind": kind, "amount": norm_amount(p.get("amount")), "direction": (str(p.get("direction") or "").upper() or None),
            "bank": bank, "last4": re.sub(r"\D", "", str(p.get("last4") or ""))[-4:] or None, "merchant": norm_merchant(p.get("merchant"))}

def snap(merchant, body):
    """Model re-spells merchants ('airteel'); replace with the closest word span actually in the SMS."""
    if "@" in merchant and merchant.lower() in body.lower():  # verbatim VPA: snapping would widen it to 'UPI-x@bank'
        return merchant
    toks = re.findall(r"[\w@.\-*]+", body)
    best, score = merchant, 0.0
    for i in range(len(toks)):
        for j in range(i + 1, min(i + 7, len(toks)) + 1):
            s = difflib.SequenceMatcher(None, merchant.lower(), " ".join(toks[i:j]).lower()).ratio()
            if s > score: best, score = " ".join(toks[i:j]), s
    return best if score >= 0.6 else merchant

assert snap("airteel payments", "Sent Rs.10 To AIRTEL PAYMENTS BANK LIMITED On") == "AIRTEL PAYMENTS"

def parse(out, body=None):
    m = re.search(r"\{[^{}]*\}", out or "", re.S)
    try: d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError: return {}
    if body and isinstance(d.get("merchant"), str) and d["merchant"]: d["merchant"] = snap(d["merchant"], body)
    return d

@torch.no_grad()
def evaluate(model, rows, bs=32, show=0):
    model.eval(); ok = {f: 0 for f in FIELDS}; exact = 0; misses = []
    for i in range(0, len(rows), bs):
        batch = rows[i:i + bs]
        enc = tok([prompt(r["body"]) for r in batch], return_tensors="pt", padding=True).to(model.device)
        out = model.generate(**enc, max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id)
        for r, o in zip(batch, out[:, enc["input_ids"].shape[1]:]):
            pred, want = norm(parse(tok.decode(o, skip_special_tokens=True), r["body"])), norm(r["label"])
            bad = [f for f in FIELDS if pred[f] != want[f]]
            for f in FIELDS: ok[f] += f not in bad
            exact += not bad; misses += [(f, want[f], pred[f], r["body"][:70].replace("\n", " ")) for f in bad]
    n = len(rows)
    print(f"n={n} exact={exact/n:.1%} " + " ".join(f"{f}={ok[f]/n:.0%}" for f in FIELDS))
    for m in misses[:show]: print("  MISS %-9s want=%r got=%r | %s" % m)
    return exact / n

# %% train (LoRA). bs 8 x accum 2: bs 16 OOMs on L4 because of 65k-vocab logits on long ads
from peft import LoraConfig, get_peft_model
import peft.tuners.lora.torchao as _tao
_tao.is_torchao_available = lambda: False  # Colab ships torchao 0.10, peft rejects it; plain LoRA doesn't need it

def encode(r):
    p = tok(prompt(r["body"]), add_special_tokens=False)["input_ids"]
    t = tok(target(r["label"]), add_special_tokens=False)["input_ids"]
    return p + t, [-100] * len(p) + t  # loss only on the JSON answer

def train_lora(epochs=3, lr=2e-4, r=16, bs=8, accum=2, seed=0):
    torch.manual_seed(seed); random.seed(seed)
    base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16).cuda()
    m = get_peft_model(base, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05, task_type="CAUSAL_LM",
                                        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    data = [encode(x) for x in train]
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr)
    nb = (len(data) + bs - 1) // bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * ((nb + accum - 1) // accum) + 1, pct_start=0.05)
    for ep in range(epochs):
        m.train(); random.shuffle(data); tot = 0; t0 = time.time()
        for j, i in enumerate(range(0, len(data), bs)):
            b = data[i:i + bs]; L = max(len(x) for x, _ in b)
            ids = torch.tensor([[tok.pad_token_id] * (L - len(x)) + x for x, _ in b]).cuda()
            lab = torch.tensor([[-100] * (L - len(y)) + y for _, y in b]).cuda()
            att = (torch.arange(L)[None, :] >= torch.tensor([L - len(x) for x, _ in b])[:, None]).long().cuda()
            loss = m(input_ids=ids, attention_mask=att, labels=lab).loss
            (loss / accum).backward(); tot += loss.item()
            if (j + 1) % accum == 0 or j == nb - 1:
                opt.step(); sched.step(); opt.zero_grad()
        print(f"epoch {ep+1} loss={tot / nb:.4f} ({time.time()-t0:.0f}s)")
        evaluate(m, dev)
    return m

lora = train_lora()
print("TEST (unseen templates):"); evaluate(lora, test, show=25)

# %% merge + export to MNN int4. PyPI `llmexport` 0.0.5 is broken; use the MNN repo's exporter.
merged = lora.merge_and_unload()
merged.save_pretrained("/content/sms-pocket-merged", safe_serialization=True)
tok.save_pretrained("/content/sms-pocket-merged")
# !git clone -q --depth 1 https://github.com/alibaba/MNN.git /content/MNN
# !pip -q install MNN
# %cd /content/MNN/transformers/llm/export
# !python llmexport.py --path /content/sms-pocket-merged --export mnn --quant_bit 4 --quant_block 64 --dst_path /content/sms-pocket-mnn
# %cd /content

# %% int4 check on masked test, then download
import MNN.llm as mllm
llm = mllm.create("/content/sms-pocket-mnn/config.json"); llm.load()
llm.set_config({"sampler_type": "greedy", "max_new_tokens": 96})
ok = 0
for r in test:
    llm.reset()
    ok += norm(parse(llm.response(f"{INSTR}\nSMS: {r['body'][:600]}", False), r["body"])) == norm(r["label"])
print(f"\nINT4 exact={ok/len(test):.1%}")
# !cd /content && zip -qr sms-pocket-mnn.zip sms-pocket-mnn -x 'sms-pocket-mnn/onnx/*' 'sms-pocket-mnn/llm.mnn.json'
# from google.colab import files; files.download("/content/sms-pocket-mnn.zip")
