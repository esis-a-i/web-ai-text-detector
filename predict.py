import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse, csv, gc, json
from pathlib import Path
import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def normalize(text, max_chars=18000):
    text = str(text).strip().replace("\r\n", "\n").replace("\r", "\n")
    return (text[:12000] + "\n" + text[-6000:]) if len(text) > max_chars else text


def encode_texts(tok, texts, max_tokens=768, max_chars=18000):
    tail, pad = min(192, max_tokens // 4), tok.pad_token_id
    head, fb = max_tokens - tail, (0 if pad != 0 else 1)
    seqs = []
    for text in texts:
        ids = [i for i in tok.encode(normalize(text, max_chars), add_special_tokens=False) if i != pad]
        seqs.append((ids[:head] + ids[-tail:]) if len(ids) > max_tokens else (ids or [fb]))
    return seqs


@torch.inference_mode()
def score_texts(texts, weights_dir=None, batch_size=32):
    wdir = Path(weights_dir) if weights_dir else Path(__file__).resolve().parent / "weights"
    cfg = json.loads((wdir / "config.json").read_text(encoding="utf-8"))
    if not texts:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int64)
    torch.manual_seed(71)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(cfg["base_model"], revision=cfg["base_revision"], local_files_only=True)
    tok.pad_token = tok.pad_token or tok.eos_token
    pad = tok.pad_token_id
    seqs = encode_texts(tok, texts, cfg["max_tokens"], cfg["max_chars"])
    order = np.argsort([len(s) for s in seqs], kind="stable")

    base = AutoModelForSequenceClassification.from_pretrained(cfg["base_model"], revision=cfg["base_revision"], dtype=dtype, local_files_only=True, use_kernels=False).to(device)
    base.config.pad_token_id, base.config.use_cache = pad, False
    if getattr(base.config, "text_config", None) is not None:
        base.config.text_config.pad_token_id, base.config.text_config.use_cache = pad, False

    adapters, stats = cfg["adapters"], cfg.get("norm_stats")
    model = PeftModel.from_pretrained(base, str(wdir / adapters[0]), adapter_name="f0")
    for i, name in enumerate(adapters[1:], 1):
        model.load_adapter(str(wdir / name), adapter_name=f"f{i}")
    model.eval()

    preds = []
    for i in range(len(adapters)):
        model.set_adapter(f"f{i}")
        out = np.zeros(len(seqs), dtype=np.float32)
        for k in range(0, len(order), batch_size):
            idx = order[k : k + batch_size]
            sel = [seqs[j] for j in idx]
            w = max(map(len, sel))
            x = torch.tensor([r + [pad] * (w - len(r)) for r in sel], device=device)
            mask = (torch.arange(w, device=device)[None, :] < torch.tensor([len(r) for r in sel], device=device)[:, None]).long()
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                lg = model(input_ids=x, attention_mask=mask, use_cache=False).logits.float()
            out[idx] = (lg[:, 0] if lg.shape[1] == 1 else (lg[:, 1] - lg[:, 0])).cpu().numpy()
        if stats:
            mu, sd = stats[i]
            out = (out - float(mu)) / float(sd)
        preds.append(out)
    scores = np.mean(preds, axis=0).astype(np.float32)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite prediction score")
    del model, base
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return scores, (scores >= float(cfg["threshold"])).astype(np.int64)


def read_inputs(path):
    p = Path(path)
    if p.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq
        t = pq.read_table(p, columns=["id", "text"])
        return [str(x) for x in t["id"].to_pylist()], [str(x) for x in t["text"].to_pylist()]
    ids, texts, seen = [], [], set()
    for i, line in enumerate(p.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        k, v = r["id"], r["text"]
        if not isinstance(k, str) or not isinstance(v, str) or k in seen:
            raise ValueError(f"Invalid or duplicate id at line {i}")
        seen.add(k)
        ids.append(k)
        texts.append(v)
    return ids, texts


def predict_file(src, dest, weights_dir=None, batch_size=32):
    ids, texts = read_inputs(src)
    scores, decisions = score_texts(texts, weights_dir=weights_dir, batch_size=batch_size)
    out = Path(dest)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "score", "pred"])
        w.writerows((k, repr(float(s)), int(p)) for k, s, p in zip(ids, scores, decisions, strict=True))
    print("Predicted", len(ids))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    a = ap.parse_args()
    predict_file(a.input, a.output, batch_size=a.batch_size)
