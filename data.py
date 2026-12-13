import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
from catboost import CatBoostClassifier
from datasets import load_dataset
from openai import OpenAI
from semhash import SemHash
from sklearn.model_selection import GroupKFold, cross_val_score

from predict import normalize

DATA, SEED = Path("data"), 71
FINEWEB_EN = [("2018-26", 2018), ("2019-26", 2019), ("2020-24", 2020), ("2021-25", 2021), ("2022-27", 2022), ("2023-23", 2023), ("2024-26", 2024), ("2025-26", 2025)]
host_of = lambda u: urlparse(str(u)).netloc.lower().removeprefix("www.")
sha16 = lambda s: hashlib.sha256(s.encode()).hexdigest()[:16]


def build_folds(public_path=DATA / "public.parquet", n_folds=5):
    df = pd.read_parquet(public_path)
    recs = [{"id": str(r.id), "text": normalize(r.text)} for r in df.itertuples(index=False)]
    dedup = SemHash.from_records(recs, columns=["text"]).self_deduplicate(threshold=0.9)
    dup_root = {d.record["id"]: d.duplicates[0][0]["id"] for d in dedup.duplicates if d.duplicates}
    gids = [sha16(dup_root.get(str(r.id), host_of(r.url) or sha16(" ".join(normalize(r.text).lower().split())))) for r in df.itertuples(index=False)]
    out = pd.DataFrame({"id": df["id"].astype(str), "group_id": gids, "fold": [int(hashlib.sha256(g.encode()).hexdigest(), 16) % n_folds for g in gids]})
    DATA.mkdir(exist_ok=True)
    out.to_csv(DATA / "folds.csv", index=False)
    print("Groups:", out.group_id.nunique(), "rows:", len(out))


def stream_web(out_dir=Path("cache/web"), per_slice=5000):
    out_dir.mkdir(parents=True, exist_ok=True)
    for dump, year in FINEWEB_EN:
        rows = []
        for row in load_dataset("HuggingFaceFW/fineweb", name=f"CC-MAIN-{dump}", split="train", streaming=True):
            txt = normalize(row["text"])
            if len(txt) >= 200:
                rows.append({"id": row["id"], "url": row["url"], "domain": host_of(row["url"]), "year": year, "lang": "en", "text": txt, "doc_hash": sha16(" ".join(txt.lower().split()))})
            if len(rows) >= per_slice:
                break
        pd.DataFrame(rows).to_parquet(out_dir / f"{dump}.parquet", index=False)


def generate_pairs(sources_path=DATA / "sources.parquet", base_url="http://127.0.0.1:8000/v1", model="Qwen/Qwen3-4B-Instruct-2507"):
    prompts, client = json.loads((DATA / "prompts.json").read_text()), OpenAI(base_url=base_url, api_key="local")
    rows = [
        {"source_id": r.id, "group_id": r.group_id, "lang": r.lang, "task": r.task, "generator": model, "label": 1,
         "text": client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompts[r.task][r.lang].format(text=r.text[:4000], lead=" ".join(r.text.split()[:28]))}], max_tokens=768, temperature=0.7).choices[0].message.content}
        for r in pd.read_parquet(sources_path).itertuples(index=False)
    ]
    pd.DataFrame(rows).to_parquet(DATA / "generated_batch.parquet", index=False)


def confound_audit():
    df = pd.read_parquet(DATA / "public.parquet").merge(pd.read_csv(DATA / "folds.csv", dtype={"id": str}), on="id")
    feats = pd.DataFrame({"nchar": df["text"].str.len(), "lang": pd.factorize(df["lang"])[0], "nlines": df["text"].str.count("\n") + 1, "md": df["text"].str.count(r"[#*`]|^- "), "blank": df["text"].str.count("\n\n")})
    clf = CatBoostClassifier(iterations=200, depth=4, random_seed=SEED, verbose=False)
    for name, cols in [("length", ["nchar"]), ("lang", ["lang"]), ("layout", ["nlines", "md", "blank"]), ("all", list(feats.columns))]:
        print(f"confound {name}: ROC-AUC={cross_val_score(clf, feats[cols], df['label'], groups=df['group_id'], cv=GroupKFold(5), scoring='roc_auc').mean():.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["folds", "web", "generate", "confounds"])
    {"folds": build_folds, "web": stream_web, "generate": generate_pairs, "confounds": confound_audit}[ap.parse_args().cmd]()
