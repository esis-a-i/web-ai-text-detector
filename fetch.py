import argparse
import json
from pathlib import Path
from huggingface_hub import snapshot_download

RESEARCH_MODELS = {
    "intfloat/multilingual-e5-small": "614241f622f53c4eeff9890bdc4f31cfecc418b3",
    "VoightKampffLabs/voi-slop-detect-4B": "2d90d6364b6ea8686479ce8e3bb6237fec064c7d",
    "Qwen/Qwen3.5-2B-Base": "b1485b2fa6df",
    "iitolstykh/GigaCheck-Classifier-Multi": None,
}


def download(research=False):
    cfg = json.loads((Path(__file__).resolve().parent / "weights" / "config.json").read_text())
    items = list(RESEARCH_MODELS.items()) if research else [(m["repo"], m.get("revision")) for m in cfg.get("models", [{"repo": cfg["base_model"], "revision": cfg["base_revision"]}])]
    for repo_id, rev in items:
        path = snapshot_download(repo_id=repo_id, revision=rev, token=False, ignore_patterns=["onnx/*", "openvino/*", "gguf/*", "original/*"])
        print(repo_id, path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--research", action="store_true")
    download(ap.parse_args().research)
