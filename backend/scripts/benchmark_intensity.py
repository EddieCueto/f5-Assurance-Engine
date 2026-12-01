"""Random Forest vs neural intensity models, and the RF+NN agreement ensemble. CPU only, offline, no Qdrant.

    docker compose run --rm benchmark                    # full run -> reports/intensity_benchmark.{md,json}
    docker compose run --rm benchmark --quick --models rf,hgb

Rebuilds documents from the mounted data with the engine's own loaders/preprocessing/rendering, then runs:

A. Incident severity (independent labels). Predict SEV1..SEV4 (ordinal 1.0/0.75/0.5/0.25) for every incident with
   severity hidden: the severity field is dropped from the features and "SEVn" is masked in the text.
   Repeated stratified k-fold.
B. Engine labels. Predict the declarative rule score (the ensemble's training target) for every document,
   out of fold, grouped by source record. NOTE: the rules are a function of the same structured fields the forest
   sees, so B measures how well each model reproduces the engine's labels - not real-world accuracy.

Threshold sweep: for each agreement threshold (points of 100), the share of documents accepted (|RF-NN| <= t)
and the error of accepted vs flagged documents. The recommended ENSEMBLE_THRESHOLD is the smallest swept value
that accepts >= 80% of documents (B) while accepted documents are at least twice as accurate as flagged ones.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
from app.config import DATA_DIR, load_config, source_config
from app.intensity import ensemble
from app.intensity.features import features
from app.intensity.rules import score_rules
from app.loaders import loader_for
from app.pipeline import build_documents, discover
from app.preprocess.run import preprocess

SEV = {"SEV1": 1.0, "SEV2": 0.75, "SEV3": 0.5, "SEV4": 0.25}
SEV_LEVELS = np.array(sorted(SEV.values(), reverse=True))
SEV_MASK = re.compile(r"\(?\bSEV\s*-?\s*\d\b\)?", re.I)
SWEEP = [0.5, 0.8, 1, 2, 3, 5, 10, 15, 20]
ALL_MODELS = ["majority", "rf", "hgb", "nn", "ensemble", "distilbert"]


# ---------------------------------------------------------------- data
def build(data_dir: Path, as_of: date):
    cfg = load_config()
    batches = []
    for path, sid in discover(data_dir, data_dir):
        loader = loader_for(path)
        if loader:
            batches.append(loader.load(path, sid, source_config(sid, cfg)))
    pp = preprocess(batches, cfg, as_of, {})
    return build_documents(batches, pp["configs"], as_of)


def neural(texts: list[str]) -> tuple[np.ndarray, float]:
    from app.intensity.model import get_scorer

    t0 = time.time()
    s = np.asarray(get_scorer().score(texts), dtype=float)
    return s, (time.time() - t0) / max(1, len(texts)) * 1000


# ---------------------------------------------------------------- metrics
def spearman(a, b) -> float:
    from scipy.stats import spearmanr

    v = spearmanr(a, b).statistic
    return float(v) if v == v else 0.0


def to_class(x: np.ndarray) -> np.ndarray:
    return SEV_LEVELS[np.abs(np.asarray(x)[:, None] - SEV_LEVELS[None, :]).argmin(1)]


def sev_metrics(pred: np.ndarray, y: np.ndarray) -> dict:
    from sklearn.metrics import f1_score

    pc, yc = to_class(pred), y
    sev1 = yc == 1.0
    return {
        "spearman": spearman(pred, y),
        "mae": float(np.abs(pred - y).mean()),
        "accuracy": float((pc == yc).mean()),
        "macro_f1": float(f1_score((yc * 100).astype(int), (pc * 100).astype(int), average="macro", zero_division=0)),
        "sev1_recall": float((pc[sev1] == 1.0).mean()) if sev1.any() else float("nan"),
    }


def agg(rows: list[dict]) -> dict:
    keys = rows[0].keys()
    return {k: {"mean": float(np.nanmean([r[k] for r in rows])), "std": float(np.nanstd([r[k] for r in rows]))} for k in keys}


def sweep(rf: np.ndarray, nn: np.ndarray, y: np.ndarray) -> list[dict]:
    out = []
    for t in SWEEP:
        ens = np.array([ensemble.decide(float(a), float(b), t)["model_score"] for a, b in zip(rf, nn)])
        acc = np.abs(rf - nn) * 100 <= t + 1e-9
        err = np.abs(ens - y)
        out.append(
            {
                "threshold": t,
                "accepted_share": float(acc.mean()),
                "mae_accepted": float(err[acc].mean()) if acc.any() else None,
                "mae_flagged": float(err[~acc].mean()) if (~acc).any() else None,
                "mae_all": float(err.mean()),
            }
        )
    return out


# ---------------------------------------------------------------- DistilBERT fine-tune (per fold)
def distilbert_fit_predict(tr_texts, tr_y, te_texts, epochs=4, lr=5e-5, batch=16, max_len=128, seed=13):
    import torch
    from app.model_registry import FINETUNE_BASE
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    base, rev = FINETUNE_BASE
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(base, revision=rev)
    model = AutoModelForSequenceClassification.from_pretrained(base, revision=rev, num_labels=1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    idx = list(range(len(tr_texts)))
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        model.train()
        rng.shuffle(idx)
        for i in range(0, len(idx), batch):
            b = idx[i : i + batch]
            enc = tok([tr_texts[j] for j in b], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
            loss = loss_fn(model(**enc).logits.squeeze(-1), torch.tensor([tr_y[j] for j in b], dtype=torch.float))
            loss.backward()
            opt.step()
            opt.zero_grad()
    model.eval()
    with torch.inference_mode():
        enc = tok(list(te_texts), truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        return torch.sigmoid(model(**enc).logits.squeeze(-1)).numpy()


# ---------------------------------------------------------------- A: incident severity
def eval_severity(docs, models, folds, repeats, nn_all, nn_ms_per_1k):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.model_selection import RepeatedStratifiedKFold

    inc = [(i, d) for i, d in enumerate(docs) if str((d.fields or {}).get("severity") or "").upper() in SEV]
    if len(inc) < 20:
        return {"skipped": f"only {len(inc)} incidents with a valid severity"}
    y = np.array([SEV[str(d.fields["severity"]).upper()] for _, d in inc])
    X = DictVectorizer(sparse=True).fit_transform([features(d, drop=("severity",)) for _, d in inc]).tocsr()
    texts = [SEV_MASK.sub("", d.text) for _, d in inc]
    leak = [t for t in texts if re.search(r"\bSEV\s*\d", t, re.I)]
    nn_raw, nn_ms = neural(texts) if ("nn" in models or "ensemble" in models) else (None, None)
    per = {m: [] for m in models}
    oof_pairs = []  # (rf, nn_cal, y) for the agreement sweep
    timings = {m: [] for m in models}
    cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=ensemble.SEED)
    for tr, te in cv.split(X, (y * 100).astype(int)):
        preds = {}
        if "majority" in models:
            vals, cnt = np.unique(y[tr], return_counts=True)
            preds["majority"] = np.full(len(te), vals[cnt.argmax()])
        if "rf" in models or "ensemble" in models:
            t0 = time.time()
            rf = ensemble.make_rf().fit(X[tr], y[tr])
            timings.setdefault("rf", []).append(time.time() - t0)
            preds["rf"] = np.clip(rf.predict(X[te]), 0, 1)
        if "hgb" in models:
            t0 = time.time()
            h = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=ensemble.SEED).fit(X[tr].toarray(), y[tr])
            timings["hgb"].append(time.time() - t0)
            preds["hgb"] = np.clip(h.predict(X[te].toarray()), 0, 1)
        if nn_raw is not None:
            preds["nn"] = ensemble.make_calibrator().fit(nn_raw[tr], y[tr]).predict(nn_raw[te])
        if "ensemble" in models and nn_raw is not None:
            preds["ensemble"] = np.array([ensemble.decide(a, b)["model_score"] for a, b in zip(preds["rf"], preds["nn"])])
            oof_pairs += list(zip(preds["rf"], preds["nn"], y[te]))
        if "distilbert" in models:
            t0 = time.time()
            preds["distilbert"] = distilbert_fit_predict([texts[i] for i in tr], y[tr], [texts[i] for i in te])
            timings["distilbert"].append(time.time() - t0)
        for m in models:
            if m in preds:
                per[m].append(sev_metrics(preds[m], y[te]))
    res = {
        "n": len(inc),
        "class_counts": {k: int((y == v).sum()) for k, v in SEV.items()},
        "folds": folds,
        "repeats": repeats,
        "masked_text_leaks": len(leak),
        "models": {m: agg(v) for m, v in per.items() if v},
        "train_seconds_per_fold": {m: float(np.mean(v)) for m, v in timings.items() if v},
        "nn_ms_per_doc": nn_ms,
    }
    if oof_pairs:
        a = np.array(oof_pairs)
        res["sweep"] = sweep(a[:, 0], a[:, 1], a[:, 2])
    return res


# ---------------------------------------------------------------- B: engine labels (rule score)
def eval_engine(docs, recs, icfgs, models, folds, nn_raw):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.model_selection import GroupKFold

    y = np.array([score_rules(r, c)[0] for r, c in zip(recs, icfgs)])
    groups = [r.source_ref for r in recs]
    vec = DictVectorizer(sparse=True)
    X = vec.fit_transform([features(d) for d in docs]).tocsr()
    w = np.ones(len(y))
    t0 = time.time()
    rf_oof, nn_oof = ensemble.oof_scores(X, y, w, groups, nn_raw if "nn" in models or "ensemble" in models else None, folds)
    rf_secs = time.time() - t0
    preds = {"rf": rf_oof}
    if "hgb" in models:
        hgb = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=folds, shuffle=True, random_state=ensemble.SEED).split(X, y, groups):
            hgb[te] = (
                HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=ensemble.SEED)
                .fit(X[tr].toarray(), y[tr])
                .predict(X[te].toarray())
            )
        preds["hgb"] = np.clip(hgb, 0, 1)
    if nn_oof is not None:
        preds["nn_raw (uncalibrated)"] = nn_raw
        preds["nn"] = nn_oof
        preds["ensemble"] = np.array([ensemble.decide(a, b)["model_score"] for a, b in zip(rf_oof, nn_oof)])
    full = ensemble.make_rf().fit(X, y)
    t1 = time.time()
    full.predict(X)
    rf_ms = (time.time() - t1) / len(y) * 1000
    imp = sorted(zip(vec.get_feature_names_out(), full.feature_importances_), key=lambda t: -t[1])[:20]
    rt = np.array([d.record_type for d in docs])
    res = {
        "n": len(y),
        "features": X.shape[1],
        "label": "declarative rule score (ensemble training target)",
        "models": {m: {"mae": float(np.abs(p - y).mean()), "spearman": spearman(p, y)} for m, p in preds.items()},
        "rf_oof_fit_seconds_total": rf_secs,
        "rf_ms_per_doc": rf_ms,
        "top_features": [{"feature": f, "importance": float(v)} for f, v in imp],
    }
    if nn_oof is not None:
        res["sweep"] = sweep(rf_oof, nn_oof, y)
        diff = np.abs(rf_oof - nn_oof) * 100
        res["diff_by_record_type"] = {
            t: {
                "n": int((rt == t).sum()),
                "median_diff": float(np.median(diff[rt == t])),
                "p90_diff": float(np.percentile(diff[rt == t], 90)),
            }
            for t in sorted(set(rt))
        }
    return res


def recommend(sw: list[dict]) -> dict:
    for s in sw:
        good = s["mae_flagged"] is None or (s["mae_accepted"] is not None and s["mae_accepted"] * 2 <= s["mae_flagged"])
        if s["accepted_share"] >= 0.8 and good:
            return {"threshold": s["threshold"], "rule": ">=80% accepted and accepted error <= half of flagged error", **s}
    best = max(sw, key=lambda s: s["accepted_share"])
    return {"threshold": best["threshold"], "rule": "fallback: no swept value met the rule; highest acceptance", **best}


# ---------------------------------------------------------------- report
def fmt(x, nd=3):
    return "–" if x is None or (isinstance(x, float) and x != x) else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def markdown(r: dict) -> str:
    L = [
        "# Intensity model benchmark: Random Forest vs neural, and the RF+NN ensemble",
        "",
        f"Data: `{r['data_dir']}` ({r['documents']} documents), as_of {r['as_of']}, generated {r['generated_at']}. "
        f"CPU threads: {r['threads']}. Neural model: `{r.get('nn_model')}`.",
        "",
    ]
    A = r.get("A", {})
    L += ["## A. Incident severity (independent labels)", ""]
    if "skipped" in A:
        L += [f"Skipped: {A['skipped']}", ""]
    else:
        L += [
            f"{A['n']} incidents {A['class_counts']}; severity removed from features and masked in text "
            f"(leaks remaining: {A['masked_text_leaks']}). Repeated stratified {A['folds']}-fold × {A['repeats']}; "
            "mean ± std over folds. SEV1=1.0, SEV2=0.75, SEV3=0.5, SEV4=0.25.",
            "",
            "| model | Spearman ↑ | MAE ↓ | accuracy ↑ | macro-F1 ↑ | SEV1 recall ↑ |",
            "|---|---|---|---|---|---|",
        ]
        for m, v in A["models"].items():
            L.append(
                f"| {m} | "
                + " | ".join(
                    f"{fmt(v[k]['mean'])} ± {fmt(v[k]['std'], 2)}" for k in ("spearman", "mae", "accuracy", "macro_f1", "sev1_recall")
                )
                + " |"
            )
        L += [
            "",
            "Train seconds per fold: "
            + ", ".join(f"{m} {s:.2f}s" for m, s in A["train_seconds_per_fold"].items())
            + (f"; DeBERTa inference {A['nn_ms_per_doc']:.1f} ms/doc" if A.get("nn_ms_per_doc") else ""),
            "",
        ]
        if A.get("sweep"):
            L += ["Agreement sweep (A):", "", "| threshold (pts) | accepted | MAE accepted | MAE flagged |", "|---|---|---|---|"]
            L += [
                f"| {s['threshold']} | {s['accepted_share']:.1%} | {fmt(s['mae_accepted'])} | {fmt(s['mae_flagged'])} |" for s in A["sweep"]
            ]
            L.append("")
    B = r.get("B", {})
    L += [
        "## B. Engine labels (rule score, all documents, out of fold)",
        "",
        "> Circular by construction: the rule score is computed from the same structured fields the forest sees, "
        "so the forest is expected to win here. B shows how faithfully each model reproduces the engine's labels and "
        "is what the agreement threshold is calibrated on; A is the real accuracy test.",
        "",
        f"{B['n']} documents, {B['features']} structured features. RF inference {B['rf_ms_per_doc']:.3f} ms/doc; "
        f"5-fold OOF fit {B['rf_oof_fit_seconds_total']:.1f}s.",
        "",
        "| model | MAE ↓ | Spearman ↑ |",
        "|---|---|---|",
    ]
    L += [f"| {m} | {fmt(v['mae'])} | {fmt(v['spearman'])} |" for m, v in B["models"].items()]
    if B.get("sweep"):
        L += [
            "",
            "Agreement sweep (B):",
            "",
            "| threshold (pts) | accepted | MAE accepted | MAE flagged | MAE all |",
            "|---|---|---|---|---|",
        ]
        L += [
            f"| {s['threshold']} | {s['accepted_share']:.1%} | {fmt(s['mae_accepted'])} | {fmt(s['mae_flagged'])} | {fmt(s['mae_all'])} |"
            for s in B["sweep"]
        ]
        L += ["", "|RF − NN| by record type (points):", "", "| record type | n | median | p90 |", "|---|---|---|---|"]
        L += [f"| {t} | {v['n']} | {v['median_diff']:.1f} | {v['p90_diff']:.1f} |" for t, v in B["diff_by_record_type"].items()]
    L += ["", "Top RF features (B):", ""] + [f"- `{f['feature']}` {f['importance']:.3f}" for f in B["top_features"]]
    if r.get("recommendation"):
        rec = r["recommendation"]
        L += [
            "",
            "## Recommended ENSEMBLE_THRESHOLD",
            "",
            f"**{rec['threshold']} points** ({rec['rule']}): {rec['accepted_share']:.1%} of documents accepted; "
            f"MAE accepted {fmt(rec['mae_accepted'])} vs flagged {fmt(rec['mae_flagged'])}.",
        ]
        s08 = next((s for s in r["B"]["sweep"] if s["threshold"] == 0.8), None)
        if s08:
            L.append(f"At 0.8 points, {s08['accepted_share']:.1%} of documents would be accepted.")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA_DIR))
    ap.add_argument("--as-of", default=os.environ.get("AS_OF") or None)
    ap.add_argument("--models", default=",".join(ALL_MODELS))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--quick", action="store_true", help="3 folds, 1 repeat, 50 trees, no DistilBERT")
    ap.add_argument("--out", default=os.environ.get("REPORT_DIR", "/reports"))
    args = ap.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.quick:
        args.folds, args.repeats, ensemble.TREES = 3, 1, 50
        models = [m for m in models if m != "distilbert"]
    from app import asof

    as_of = date.fromisoformat(args.as_of) if args.as_of else asof.resolve(DATA_DIR)[0]

    t0 = time.time()
    docs, recs, icfgs = build(Path(args.data), as_of)
    print(f"built {len(docs)} documents in {time.time() - t0:.0f}s")
    nn_raw, nn_ms, nn_name = None, None, None
    if "nn" in models or "ensemble" in models:
        nn_raw, nn_ms = neural([d.text for d in docs])
        from app.intensity.model import get_scorer

        nn_name = get_scorer().name
        print(f"neural scores done ({nn_ms:.1f} ms/doc)")
    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "data_dir": args.data,
        "as_of": as_of.isoformat(),
        "documents": len(docs),
        "threads": ensemble._threads(),
        "models": models,
        "trees": ensemble.TREES,
        "nn_model": nn_name,
    }
    report["A"] = eval_severity(docs, models, args.folds, args.repeats, nn_raw, nn_ms)
    print("A done")
    report["B"] = eval_engine(docs, recs, icfgs, models, args.folds, nn_raw)
    report["B"]["nn_ms_per_doc"] = nn_ms
    print("B done")
    if report["B"].get("sweep"):
        report["recommendation"] = recommend(report["B"]["sweep"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "intensity_benchmark.json").write_text(json.dumps(report, indent=2, default=float))
    (out / "intensity_benchmark.md").write_text(markdown(report))
    print(markdown(report))
    print(f"written to {out}/intensity_benchmark.(md|json) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
