import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import csv
import gc
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from transformers import AutoModel, AutoTokenizer


def normalize(text, max_chars=18000):
    text = str(text).strip().replace("\r\n", "\n").replace("\r", "\n")
    if len(text) > max_chars:
        return text[:12000] + "\n" + text[-6000:]
    return text


class LoRAProjection(nn.Module):
    def __init__(self, layer, rank=8):
        super().__init__()
        self.original = layer
        self.left = nn.Linear(layer.in_features, rank, bias=False)
        self.right = nn.Linear(rank, layer.out_features, bias=False)
        nn.init.zeros_(self.right.weight)

    def forward(self, x):
        return self.original(x) + 2.0 * self.right(self.left(x)).to(x.dtype)


class DecoderDetector(nn.Module):
    def __init__(self, base_model, revision, device, rank=8, layers=12):
        super().__init__()
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.net = AutoModel.from_pretrained(
            base_model, revision=revision, dtype=dtype, attn_implementation="eager"
        )
        self.net.requires_grad_(False)
        for block in self.net.layers[-layers:]:
            for name in ("q_proj", "v_proj", "o_proj"):
                setattr(block.self_attn, name, LoRAProjection(getattr(block.self_attn, name), rank))
            block.mlp.down_proj = LoRAProjection(block.mlp.down_proj, rank)
        d = 2 * self.net.config.hidden_size
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.12), nn.Linear(d, 1))
        self.to(device)

    def forward(self, x, mask):
        h = self.net(x, attention_mask=mask, use_cache=False).last_hidden_state
        valid = mask.sum(-1)
        last = h[torch.arange(x.size(0), device=x.device), valid - 1]
        avg = (h.float() * mask.unsqueeze(-1)).sum(1) / valid.unsqueeze(1)
        return self.head(torch.cat([avg, last.float()], dim=1)).squeeze(1).float()


@torch.inference_mode()
def score_texts(texts, weights_dir=None, batch_size=16):
    weights_dir = Path(weights_dir) if weights_dir else Path(__file__).resolve().parent / "weights"
    cfg = json.loads((weights_dir / "config.json").read_text(encoding="utf-8"))
    if not texts:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int64)
    torch.manual_seed(71)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(cfg["base_model"], revision=cfg["base_revision"])
    eos = tok.eos_token_id
    max_tok = cfg["max_tokens"]
    seqs = []
    for text in texts:
        p = tok.encode(normalize(text, cfg["max_chars"]), add_special_tokens=False)
        if len(p) > max_tok - 2:
            p = p[: max_tok - 130] + p[-128:]
        seqs.append([eos] + p + [eos])
    order = np.argsort([len(s) for s in seqs], kind="stable")
    model = DecoderDetector(
        cfg["base_model"], cfg["base_revision"], device, cfg["lora_rank"], cfg["lora_layers"]
    )
    preds = []
    for fname in cfg["decoder_files"]:
        state = load_file(str(weights_dir / fname), device="cpu")
        model.load_state_dict(state, strict=False)
        model.eval()
        out = np.zeros(len(seqs), dtype=np.float32)
        for k in range(0, len(order), batch_size):
            idx = order[k : k + batch_size]
            sel = [seqs[i] for i in idx]
            width = max(map(len, sel))
            x = torch.tensor([r + [eos] * (width - len(r)) for r in sel], device=device)
            lens = torch.tensor([len(r) for r in sel], device=device)
            mask = (torch.arange(width, device=device)[None, :] < lens[:, None]).long()
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                out[idx] = model(x, mask).cpu().numpy()
        preds.append(out)
    scores = np.mean(preds, axis=0).astype(np.float32)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite prediction score")
    decisions = (scores >= float(cfg["threshold"])).astype(np.int64)
    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return scores, decisions


def read_inputs(path):
    p = Path(path)
    if p.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        tbl = pq.read_table(p, columns=["id", "text"])
        return [str(x) for x in tbl["id"].to_pylist()], [str(x) for x in tbl["text"].to_pylist()]
    ids, texts, seen = [], [], set()
    with p.open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            key, text = row["id"], row["text"]
            if not isinstance(key, str) or not isinstance(text, str):
                raise TypeError(f"Expected string id and text at line {i}")
            if key in seen:
                raise ValueError(f"Duplicated id at line {i}")
            seen.add(key)
            ids.append(key)
            texts.append(text)
    return ids, texts


def predict_file(src, dest, weights_dir=None, batch_size=16):
    ids, texts = read_inputs(src)
    scores, decisions = score_texts(texts, weights_dir=weights_dir, batch_size=batch_size)
    out = Path(dest)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "score", "pred"])
        for key, s, p in zip(ids, scores, decisions, strict=True):
            w.writerow([key, repr(float(s)), int(p)])
    print("Predicted", len(ids))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    predict_file(args.input, args.output, batch_size=args.batch_size)
