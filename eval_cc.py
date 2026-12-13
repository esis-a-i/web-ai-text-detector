import argparse
from pathlib import Path
from urllib.parse import urlparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2_contingency
from evaluate import evaluate

RESULTS, SEED = Path("results"), 71
COLS = ["year", "lang", "domain", "n_docs", "raw_share", "corrected_share", "ci_low", "ci_high"]
binomial_ci = lambda k, n, a=0.05 / 3: (float((c := binomtest(int(k), int(n)).proportion_ci(1.0 - a, method="exact")).low), float(c.high))
adjust = lambda q, f, t: np.nan if t <= f else float(np.clip((q - f) / (t - f), 0.0, 1.0))


def estimate_slice(rows, year, lang, name, cal):
    n, k = len(rows), int(rows["pred"].sum())
    q, (lo, hi) = k / n, binomial_ci(k, n)
    counts = rows.groupby("domain")["pred"].agg(["sum", "count"]).to_numpy()
    if len(counts) > 1 and n > 40:
        rng = np.random.default_rng(SEED)
        rates = np.concatenate([(t := counts[rng.integers(len(counts), size=(100, len(counts)))].sum(1))[:, 0] / t[:, 1] for _ in range(20)])
        a, b = np.quantile(rates, [0.05 / 6, 1 - 0.05 / 6])
        lo, hi = min(lo, float(a)), max(hi, float(b))
    c = cal[lang]
    left, right = (0.0, 1.0) if c["tp_lo"] <= c["fp_hi"] else (adjust(lo, c["fp_hi"], c["tp_hi"]), adjust(hi, c["fp_lo"], c["tp_lo"]))
    return dict(year=int(year), lang=lang, domain=name, n_docs=n, raw_share=q, corrected_share=adjust(q, c["fpr"], c["tpr"]), ci_low=left, ci_high=right)


def standardize_topics(web):
    recs, terms = [], []
    for lang, g in web.groupby("lang"):
        early = g[g.year <= 2021]
        ref = early.groupby("topic")["pred"].agg(["mean", "size"]).assign(weight=lambda d: d["size"] / len(early))
        for y, p in g.groupby("year"):
            r = p.groupby("topic")["pred"].agg(["mean", "size"]).reindex(ref.index)
            recs.append(dict(lang=lang, year=int(y), n=len(p), reference=float(early.pred.mean()), raw=float(p.pred.mean()), standardized=float(r["mean"] @ ref["weight"]), composition=float(r["mean"] @ (r["size"] / len(p) - ref["weight"])), within=float((r["mean"] - ref["mean"]) @ ref["weight"])))
            terms.extend(dict(lang=lang, year=int(y), topic=k, n=int(v["size"]), raw=float(v["mean"]), weight=float(v["size"] / len(p)), early_raw=float(ref.loc[k, "mean"]), early_weight=float(ref.loc[k, "weight"])) for k, v in r.iterrows())
    return pd.DataFrame(recs), pd.DataFrame(terms)


def topic_contrast(group, n_boot=2000):
    part = group[(group.year <= 2021) | (group.year == 2024)].reset_index(drop=True)
    yr, tp, hs, y = (part.year == 2024).astype(int).to_numpy(), pd.factorize(part.topic, sort=True)[0], pd.factorize(part.domain, sort=True)[0], part.pred.to_numpy()
    k = tp.max() + 1

    def calc(w):
        fq = np.bincount(k * yr + tp, weights=w, minlength=2 * k).reshape(2, k)
        rt = np.bincount(k * yr + tp, weights=w * y, minlength=2 * k).reshape(2, k) / fq
        wt = fq / fq.sum(axis=1, keepdims=True)
        ref, tgt = (rt * wt).sum(axis=1)
        std = rt[1] @ wt[0]
        return tgt - ref, std - ref, tgt - std

    center, rng = calc(np.ones(len(part))), np.random.default_rng(SEED)
    lo, hi = np.quantile([calc(rng.exponential(size=hs.max() + 1)[hs]) for _ in range(n_boot)], [0.025, 0.975], axis=0)
    return [dict(lang=part.lang.iloc[0], n=len(part), hosts=int(hs.max() + 1), outcome=key, delta=float(center[i]), low=float(lo[i]), high=float(hi[i]), n_boot=n_boot) for i, key in enumerate(("total", "within", "composition"))]


def early_fpr_table(neg):
    rows = []
    for lang, f in neg.groupby("lang"):
        ct = pd.crosstab(f.year, f.pred)
        stat, p, dof, _ = chi2_contingency(ct)
        rows.extend(dict(lang=lang, year=int(y), n=int(r.sum()), fp=int(r[1]), fpr=float(r[1] / r.sum()), chi2_all_years=float(stat), df=int(dof), p_all_years=float(p)) for y, r in ct.iterrows())
    return pd.DataFrame(rows)


def plot_cc_share(overall, dest=RESULTS / "cc_share.svg"):
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    for lang, col, lbl in [("en", "#1f5a99", "English (FineWeb)"), ("ru", "#c04b2d", "Russian (FineWeb-2)")]:
        s = overall[overall.lang == lang].sort_values("year")
        ax.plot(s.year, s.corrected_share * 100, marker="o", lw=2.0, color=col, label=lbl)
        ax.fill_between(s.year, s.ci_low * 100, s.ci_high * 100, color=col, alpha=0.14)
    ax.axvline(2022, color="#666666", ls="--", lw=1.0)
    ax.text(2022.08, 92, "ChatGPT (late 2022)", fontsize=8.5, color="#555555")
    ax.set(ylabel="Estimated LLM share (%)", xlabel="Crawl year", ylim=(-2, 102))
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(dest, format="svg")
    plt.close(fig)


def recompute_cc(public_path=Path("data/public.parquet")):
    web, neg, cal_src, pt = [pd.read_csv(RESULTS / f, dtype={"id": str}) for f in ("cc_predictions.csv", "cc_negatives.csv", "calibration_sources.csv", "paired_test_5fold.csv")]
    cal_df = pd.DataFrame([dict(lang=l, fp=(fp := int((n := neg[neg.lang == l]).pred.sum())), n_neg=len(n), fpr=fp / len(n), fp_lo=(fc := binomial_ci(fp, len(n)))[0], fp_hi=fc[1], tp=(tp := int((p := cal_src[cal_src.lang == l]).pred.sum())), n_pos=len(p), tpr=tp / len(p), tp_lo=(tc := binomial_ci(tp, len(p)))[0], tp_hi=tc[1], alternative_fpr=float(pt[(pt.lang == l) & (pt.label == 0)].pred.mean()), alternative_tpr=float(pt[(pt.lang == l) & (pt.label == 1)].pred.mean())) for l in sorted(neg.lang.unique())])
    cal_df.to_csv(RESULTS / "calibration.csv", index=False)
    cal = cal_df.set_index("lang").to_dict(orient="index")

    overall = [estimate_slice(g, y, l, "ALL", cal) for (y, l), g in web.groupby(["year", "lang"])]
    top = web.groupby(["lang", "domain"]).size().rename("docs").reset_index().sort_values(["lang", "docs", "domain"], ascending=[True, False, True]).groupby("lang").head(10)
    top.to_csv(RESULTS / "largest_domains.csv", index=False)
    domains = [estimate_slice(g, y, l, d, cal) for (y, l, d), g in web.merge(top[["lang", "domain"]], on=["lang", "domain"], validate="many_to_one").groupby(["year", "lang", "domain"])]
    pd.DataFrame(overall + domains)[COLS].sort_values(["lang", "year", "domain"]).to_csv("cc_share.csv", index=False)
    plot_cc_share(pd.DataFrame(overall))

    pd.DataFrame([dict(year=r["year"], lang=r["lang"], raw=r["raw_share"], unbounded=(r["raw_share"] - cal[r["lang"]]["fpr"]) / (cal[r["lang"]]["tpr"] - cal[r["lang"]]["fpr"]), main=r["corrected_share"], paired_negatives=adjust(r["raw_share"], cal[r["lang"]]["alternative_fpr"], cal[r["lang"]]["tpr"]), all_generators=adjust(r["raw_share"], cal[r["lang"]]["fpr"], cal[r["lang"]]["alternative_tpr"])) for r in overall]).to_csv(RESULTS / "sensitivity.csv", index=False)
    early_fpr_table(neg).to_csv(RESULTS / "early_fpr.csv", index=False)

    web_t = web.merge(pd.read_csv(RESULTS / "topic_ids.csv", dtype={"id": str}), on="id", validate="1:1")
    pd.DataFrame([{**estimate_slice(g, y, l, str(t), cal), "topic": int(t)} for (y, l, t), g in web_t.groupby(["year", "lang", "topic"])])[["year", "lang", "topic", "n_docs", "raw_share", "corrected_share", "ci_low", "ci_high"]].to_csv(RESULTS / "cc_topics.csv", index=False)
    ann, det = standardize_topics(web_t)
    ann.to_csv(RESULTS / "composition.csv", index=False)
    det.to_csv(RESULTS / "composition_detail.csv", index=False)
    pd.DataFrame([r for _, g in web_t.groupby("lang") for r in topic_contrast(g)]).to_csv(RESULTS / "composition_changes.csv", index=False)
    pd.DataFrame([dict(year=int(y), lang=l, n_reference=len(ref := neg[(neg.year != y) & (neg.lang == l)]), fpr_other_years=(f := float(ref.pred.mean())), raw_share=(q := float(p.pred.mean())), unclipped=(q - f) / (cal[l]["tpr"] - f), corrected_share=adjust(q, f, cal[l]["tpr"])) for (y, l), p in web.groupby(["year", "lang"]) if y < 2022]).to_csv(RESULTS / "early_leave_year_out.csv", index=False)
    pd.DataFrame([dict(generator=gen, lang=l, n=len(d), tp=int(d.pred.sum()), tpr=(t := float(d.pred.mean())), fpr=cal[l]["fpr"], q_2024=(q24 := float(web[(web.year == 2024) & (web.lang == l)].pred.mean())), p_2024=adjust(q24, cal[l]["fpr"], t)) for (gen, l), d in pt[pt.label == 1].groupby(["generator", "lang"])]).to_csv(RESULTS / "tpr_scenarios.csv", index=False)

    oof = pd.read_csv(RESULTS / "public_oof.csv", dtype={"id": str})
    pcol = "pred_voi4b_q35" if "pred_voi4b_q35" in oof.columns else "pred_decoder"
    pd.DataFrame([dict(lang=l, fp=int((n0 := oof[(oof.lang == l) & (oof.label == 0)])[pcol].sum()), n_neg=len(n0), fpr=(f := float(n0[pcol].mean())), tp=int((p1 := oof[(oof.lang == l) & (oof.label == 1)])[pcol].sum()), n_pos=len(p1), tpr=(t := float(p1[pcol].mean())), q_2024=(q24 := float(web[(web.year == 2024) & (web.lang == l)].pred.mean())), p_2024=adjust(q24, f, t)) for l in ("en", "ru")]).to_csv(RESULTS / "public_calibration.csv", index=False)

    if public_path.exists():
        pub_hosts = {urlparse(str(u)).netloc.lower().removeprefix("www.") for u in pd.read_parquet(public_path)["url"]}
        pd.DataFrame([{**(fr := estimate_slice(u := p[~p.domain.isin(pub_hosts)], y, l, "EXCLUDED_PUBLIC_HOSTS", cal)), "removed": len(p) - len(u), "delta": fr["corrected_share"] - estimate_slice(p, y, l, "ALL", cal)["corrected_share"]} for (y, l), p in web.groupby(["year", "lang"])]).to_csv(RESULTS / "sensitivity_hosts.csv", index=False)
    print(pd.DataFrame(overall).round(4).to_string(index=False))


def print_oof():
    oof = pd.read_csv(RESULTS / "public_oof.csv", dtype={"id": str})
    labels = oof[["id", "group_id", "label", "lang", "length", "generator"]]
    for m in [c[5:] for c in oof.columns if c.startswith("pred_")]:
        r = evaluate(labels, oof[["id", m, "pred_" + m]].set_axis(["id", "score", "pred"], axis=1), n_boot=0)
        print(f"{m:12s} AP={r['pr_auc']:.4f} ROC={r['roc_auc']:.4f} TPR@1%={r['tpr_at_fpr_1pct']:.4f} F1={r['f1']:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cc", "oof"])
    ap.add_argument("--public", default="data/public.parquet")
    a = ap.parse_args()
    recompute_cc(Path(a.public)) if a.cmd == "cc" else print_oof()
