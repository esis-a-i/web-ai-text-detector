import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import textstat
import torch
from catboost import CatBoostClassifier
from datasets import Dataset
from lightgbm import LGBMClassifier
from openai import OpenAI
from peft import LoraConfig, TaskType, get_peft_model
from safetensors.torch import load_file, save_file
from sentence_transformers import SentenceTransformer
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import average_precision_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments

from predict import encode_texts, normalize

DATA, WEIGHTS, SEED = Path("data"), Path("weights"), 71
BASE_ID, BASE_REV = "VoightKampffLabs/voi-slop-detect-4B", "2d90d6364b6ea8686479ce8e3bb6237fec064c7d"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj", "up_proj", "down_proj"]


def load_public():
    df = pd.read_parquet(DATA / "public.parquet").merge(pd.read_csv(DATA / "folds.csv", dtype={"id": str, "group_id": str}), on="id", validate="1:1")
    df["clean"] = df["text"].map(normalize)
    return df


def style_features(texts):
    return pd.DataFrame([{"nchar": len(t), "nwords": len(w := t.split()), "nlines": len(t.splitlines() or [""]), "uniq": len(set(t.lower().split())) / max(len(w), 1), "flesch": textstat.flesch_reading_ease(t) if t else 0.0, "avg_sent": textstat.avg_sentence_length(t) if t else 0.0, "punct": sum(t.count(c) for c in ",.;:!?\u2014\u2013-()[]") / max(len(t), 1), "md": sum(t.count(c) for c in "#*`") / max(len(t), 1)} for t in texts])


def train_classic(df, kind="tfidf"):
    oof = np.zeros(len(df), dtype=np.float32)
    X = SentenceTransformer("intfloat/multilingual-e5-small").encode(["passage: " + s[:5000] for s in df["clean"]], batch_size=64, normalize_embeddings=True) if kind == "embedding" else (style_features(df["clean"]) if kind == "style" else df["clean"].str[:10000])
    for fold in range(5):
        te = df["fold"].to_numpy() == fold
        tr = ~te
        if kind == "tfidf":
            clf = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, max_features=120000, sublinear_tf=True), LogisticRegression(C=2.0, max_iter=500, class_weight="balanced", random_state=SEED))
            oof[te] = clf.fit(X.loc[tr], df.loc[tr, "label"]).decision_function(X.loc[te])
        elif kind == "kaggle_voting":
            clf = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=80000, sublinear_tf=True), VotingClassifier([("mnb", MultinomialNB(alpha=0.02)), ("sgd", SGDClassifier(loss="modified_huber", max_iter=2000, random_state=SEED)), ("lgb", LGBMClassifier(n_estimators=300, learning_rate=0.05, random_state=SEED, verbose=-1)), ("cat", CatBoostClassifier(iterations=300, learning_rate=0.05, random_seed=SEED, verbose=False))], voting="soft", weights=[1, 2, 2, 2]))
            oof[te] = clf.fit(X.loc[tr], df.loc[tr, "label"]).predict_proba(X.loc[te])[:, 1]
        elif kind == "style":
            oof[te] = CatBoostClassifier(iterations=500, depth=6, learning_rate=0.05, random_seed=SEED, verbose=False).fit(X.loc[tr], df.loc[tr, "label"]).predict(X.loc[te], prediction_type="RawFormulaVal")
        else:
            oof[te] = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced", random_state=SEED).fit(X[tr], df.loc[tr, "label"]).decision_function(X[te])
    print(f"{kind} OOF PR-AUC: {average_precision_score(df['label'], oof):.4f}")
    return oof


class BCETrainer(Trainer):
    def __init__(self, *args, pos_weight=1.75, **kwargs):
        super().__init__(*args, **kwargs)
        self.pos_weight = float(pos_weight)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels").float()
        out = model(**inputs)
        lg = out.logits.squeeze(-1).float()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(lg, labels, pos_weight=torch.tensor(self.pos_weight, device=lg.device))
        return (loss, out) if return_outputs else loss


def train_neural(df, kind="decoder", fold=0, epochs=2, out_dir="cache/trainer"):
    f = df["fold"].to_numpy()
    val_m, tr_m = f == ((fold + 1) % 5), (f != fold) & (f != ((fold + 1) % 5))
    if kind == "decoder":
        tok = AutoTokenizer.from_pretrained(BASE_ID, revision=BASE_REV)
        tok.pad_token = tok.pad_token or tok.eos_token
        seqs = encode_texts(tok, df["text"], max_tokens=768)
        ds_tr, ds_va = [Dataset.from_dict({"input_ids": [seqs[i] for i in np.where(m)[0]], "attention_mask": [[1] * len(seqs[i]) for i in np.where(m)[0]], "labels": df.loc[m, "label"].astype(int).tolist()}) for m in (tr_m, val_m)]
        base = AutoModelForSequenceClassification.from_pretrained(BASE_ID, revision=BASE_REV, num_labels=1, dtype=torch.bfloat16, use_kernels=False)
        base.config.pad_token_id = base.config.text_config.pad_token_id = tok.pad_token_id
        base.config.use_cache = base.config.text_config.use_cache = False
        model = get_peft_model(base, LoraConfig(task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16, lora_dropout=0.05, target_modules=LORA_TARGETS, exclude_modules=r".*visual.*", layers_to_transform=list(range(16, 32)), layers_pattern="layers", modules_to_save=["score"]))
        trainer_cls, kw, lr, bs, ga = BCETrainer, {"pos_weight": float(np.sqrt((1 - df.loc[tr_m, "label"]).sum() / max(df.loc[tr_m, "label"].sum(), 1)))}, 1e-4, 4, 4
    else:
        tok = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-small")
        ds_tr, ds_va = [Dataset.from_pandas(df.loc[m, ["clean", "label"]]).map(lambda r: tok(r["clean"], truncation=True, max_length=384), batched=True) for m in (tr_m, val_m)]
        model, trainer_cls, kw, lr, bs, ga = AutoModelForSequenceClassification.from_pretrained("intfloat/multilingual-e5-small", num_labels=2, dtype=torch.bfloat16), Trainer, {}, 2e-5, 16, 1

    args = TrainingArguments(output_dir=f"{out_dir}/{kind}_f{fold}", learning_rate=lr, per_device_train_batch_size=bs, per_device_eval_batch_size=16, gradient_accumulation_steps=ga, num_train_epochs=epochs, weight_decay=0.02, warmup_steps=0.08, lr_scheduler_type="cosine", max_grad_norm=1.0, bf16=torch.cuda.is_available(), eval_strategy="epoch", save_strategy="epoch", save_total_limit=1, load_best_model_at_end=True, metric_for_best_model="pr_auc", greater_is_better=True, remove_unused_columns=False, label_names=["labels"], seed=SEED + fold, report_to="none")
    trainer = trainer_cls(model=model, args=args, train_dataset=ds_tr, eval_dataset=ds_va, processing_class=tok, data_collator=DataCollatorWithPadding(tok), compute_metrics=lambda ep: {"pr_auc": float(average_precision_score(ep[1], ep[0][:, 1] - ep[0][:, 0] if ep[0].ndim == 2 else ep[0].squeeze(-1)))}, **kw)
    trainer.train()
    if kind == "decoder":
        dest = WEIGHTS / f"fold{fold}"
        model.save_pretrained(str(dest))
        ap = dest / "adapter_model.safetensors"
        save_file({k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in load_file(str(ap)).items()}, str(ap))
    print(f"{kind} fold{fold}:", trainer.evaluate())


def run_judge(df, base_url="http://127.0.0.1:8000/v1", model="Qwen/Qwen3-4B-Instruct-2507"):
    client, scores = OpenAI(base_url=base_url, api_key="local"), []
    for text in df["clean"]:
        diffs = []
        for a, b in [("human", "AI"), ("AI", "human")]:
            r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": f"Classify text as A ({a}) or B ({b}). Reply with one letter A or B.\n\n{text[:2400]}"}], max_tokens=1, temperature=0.0, logprobs=True, top_logprobs=5)
            lp = {t.token.strip(): t.logprob for t in r.choices[0].logprobs.content[0].top_logprobs}
            diffs.append((lp.get("B", -20.0) - lp.get("A", -20.0)) if a == "human" else (lp.get("A", -20.0) - lp.get("B", -20.0)))
        scores.append(float(np.mean(diffs)))
    return np.asarray(scores, dtype=np.float32)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tfidf", "kaggle_voting", "style", "embedding", "encoder", "decoder", "judge"])
    ap.add_argument("--fold", type=int, default=0)
    a = ap.parse_args()
    df = load_public()
    train_classic(df, a.cmd) if a.cmd in {"tfidf", "kaggle_voting", "style", "embedding"} else (train_neural(df, a.cmd, fold=a.fold) if a.cmd in {"encoder", "decoder"} else run_judge(df))
