import argparse
import json
from pathlib import Path
from huggingface_hub import snapshot_download

RESEARCH_MODELS = {
    "VoightKampffLabs/voi-slop-detect-4B": "2d90d6364b6ea8686479ce8e3bb6237fec064c7d",
    "iitolstykh/GigaCheck-Classifier-Multi": "1b885318d0317a7c7138a52b3b53e0c747604da4",
    "intfloat/multilingual-e5-small": "614241f622f53c4eeff9890bdc4f31cfecc418b3",
    "Qwen/Qwen3-0.6B-Base": "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
    "Qwen/Qwen3-1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    "Qwen/Qwen3-4B-Instruct-2507": "cdbee75f17c01a7cc42f958dc650907174af0554",
    "microsoft/Phi-3.5-mini-instruct": "2fe192450127e6a83f7441aef6e3ca586c338b77",
}


def download(research=False):
    cfg = json.loads((Path(__file__).resolve().parent / "weights" / "config.json").read_text())
    items = list(RESEARCH_MODELS.items()) if research else [(cfg["base_model"], cfg["base_revision"])]
    for repo_id, rev in items:
        path = snapshot_download(repo_id=repo_id, revision=rev, token=False, ignore_patterns=["onnx/*", "openvino/*", "gguf/*", "original/*"])
        print(repo_id, path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--research", action="store_true")
    download(ap.parse_args().research)
