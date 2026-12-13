import argparse, json, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
import pandas as pd
from eval_cc import binomial_ci, early_fpr_table, estimate_slice, standardize_topics
from evaluate import evaluate

RESULTS = Path("results")
read_csv = lambda p: pd.read_csv(p, dtype={"id": str, "group_id": str}, float_precision="round_trip")


def verify_cpu():
    oof, folds = read_csv(RESULTS / "public_oof.csv"), read_csv("data/folds.csv")
    assert len(oof) == 4113 and oof.id.is_unique and int(oof.label.sum()) == 993 and oof.groupby("group_id").fold.nunique().max() == 1
    assert len(oof.merge(folds, on=["id", "group_id", "fold"], validate="1:1")) == 4113
    summary, overall = json.loads((RESULTS / "official_oof.json").read_text()), read_csv(RESULTS / "metrics.csv").query("section == 'oof'").set_index("method")
    labels = oof[["id", "group_id", "label", "lang", "length", "generator"]]
    for name in summary:
        exp = evaluate(labels, oof[["id", name, "pred_" + name]].set_axis(["id", "score", "pred"], axis=1), n_boot=0)
        assert all(np.isclose(summary[name][k], exp[k], atol=1e-10) and np.isclose(overall.at[name, k], exp[k], atol=1e-10) for k in ("pr_auc", "roc_auc", "tpr_at_fpr_1pct", "f1", "fpr", "tpr"))
    assert read_csv(RESULTS / "heldout_generators.csv").tag.nunique() == 6 and len(read_csv(RESULTS / "family_metrics.csv")) == 44
    cfg = json.loads(Path("weights/config.json").read_text())
    assert all((Path("weights") / a / "adapter_model.safetensors").exists() for a in cfg.get("adapters", []))
    assert len(pd.read_parquet("data/pairs.parquet")) == 1600 and pd.read_parquet("data/matched.parquet").groupby("group_id").length.nunique().eq(1).all()
    cc, web, neg, pos = read_csv("cc_share.csv"), read_csv(RESULTS / "cc_predictions.csv"), read_csv(RESULTS / "cc_negatives.csv"), read_csv(RESULTS / "calibration_sources.csv")
    assert list(cc.columns) == ["year", "lang", "domain", "n_docs", "raw_share", "corrected_share", "ci_low", "ci_high"]
    assert not (set(web.domain) & set(neg.domain)) and len(web) == int(cc[cc.domain == "ALL"].n_docs.sum()) == 22221 and len(neg) == 2000 and len(pos) == 80
    cal = read_csv(RESULTS / "calibration.csv").set_index("lang").to_dict(orient="index")
    for l in ("en", "ru"):
        assert np.isclose(cal[l]["fpr"], neg.loc[neg.lang == l, "pred"].mean()) and np.isclose(cal[l]["tpr"], pos.loc[pos.lang == l, "pred"].mean())
        for grp, pre in ((neg, "fp"), (pos, "tp")):
            s = grp.loc[grp.lang == l, "pred"]
            assert np.allclose(binomial_ci(int(s.sum()), len(s)), [cal[l][pre + "_lo"], cal[l][pre + "_hi"]])
        for r in cc[cc.lang == l].itertuples():
            sub = web[(web.year == r.year) & (web.lang == l) & ((web.domain == r.domain) if r.domain != "ALL" else True)]
            exp = estimate_slice(sub, r.year, l, r.domain, cal)
            assert len(sub) == r.n_docs and np.allclose([exp["raw_share"], exp["corrected_share"], exp["ci_low"], exp["ci_high"]], [r.raw_share, r.corrected_share, r.ci_low, r.ci_high], atol=1e-10)
    ann, det = standardize_topics(web.merge(read_csv(RESULTS / "topic_ids.csv"), on="id", validate="1:1"))
    pd.testing.assert_frame_equal(ann, read_csv(RESULTS / "composition.csv"), check_exact=False)
    pd.testing.assert_frame_equal(det, read_csv(RESULTS / "composition_detail.csv"), check_exact=False)
    pd.testing.assert_frame_equal(early_fpr_table(neg), read_csv(RESULTS / "early_fpr.csv"), check_exact=False)
    print("CPU verification passed: 4113 OOF, 6 LOGO, 44 family evals, 800 matched, 22221 web rows, cc_share.csv")


def verify_gpu(public_path):
    pub = pd.read_parquet(public_path)
    with tempfile.TemporaryDirectory() as tmp:
        tmp, runs, outs = Path(tmp), {}, []
        in3k = tmp / "in3k.jsonl"
        in3k.write_text("\n".join(json.dumps({"id": str(r.id), "text": str(r.text)}, ensure_ascii=False) for r in pub.iloc[:3000].itertuples(index=False)) + "\n", encoding="utf-8")
        for k in (1, 2):
            out_csv, t0 = tmp / f"out_{k}.csv", time.perf_counter()
            subprocess.run([sys.executable, "predict.py", "--input", str(in3k), "--output", str(out_csv)], check=True)
            df = read_csv(out_csv)
            assert len(df) == 3000 and np.isfinite(df.score).all()
            runs[f"run_{k}"] = {"n": len(df), "seconds": round(time.perf_counter() - t0, 2)}
            outs.append(df)
        delta, flips = float(np.abs(outs[0].score - outs[1].score).max()), int((outs[0].pred != outs[1].pred).sum())
        assert flips == 0 and delta <= 1e-3
        edges = [{"id": "0001", "text": ""}, {"id": "0002", "text": "   \n\r\n  "}, {"id": "0003,comma", "text": "Hello 😀 привет"}, {"id": "0004", "text": "a " * 325000}]
        (tmp / "edge.jsonl").write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in edges) + "\n", encoding="utf-8")
        subprocess.run([sys.executable, "predict.py", "--input", str(tmp / "edge.jsonl"), "--output", str(tmp / "edge.csv")], check=True)
        edf = read_csv(tmp / "edge.csv")
        assert list(edf.id) == [e["id"] for e in edges] and np.isfinite(edf.score).all()
        subprocess.run([sys.executable, "predict.py", "--input", str(public_path), "--output", str(RESULTS / "public_replay.csv")], check=True)
        ev = evaluate(pub, read_csv(RESULTS / "public_replay.csv"), n_boot=0)
        report = {**runs, "repeated": {"decisions_changed": flips, "score_max_delta": delta}, "edge_cases": len(edf), "public_interface_check": {k: round(float(ev[k]), 4) for k in ("pr_auc", "roc_auc", "f1")}}
        (RESULTS / "selftest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("GPU verification passed:", json.dumps(report))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--public", default="data/public.parquet")
    a = ap.parse_args()
    if a.cpu or not a.gpu:
        verify_cpu()
    if a.gpu:
        verify_gpu(a.public)
