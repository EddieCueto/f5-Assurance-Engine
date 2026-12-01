"""Fine-tune a BERT-family regression model for intensity (importance) scoring. CPU-friendly, offline.

Labels = weak supervision from the current hybrid intensity stored in Qdrant (rules + zero-shot), overridden
and up-weighted by human labels collected through POST /intensity/feedback.

    docker compose exec engine python scripts/train_intensity.py --epochs 2
    curl -X POST localhost:8000/intensity/reload       # switch the engine to the new model
    curl -X POST localhost:8000/ingest/path -d '{}'     # re-score documents
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import torch
from app import store
from app.intensity.model import FINETUNED_DIR
from app.model_registry import FINETUNE_BASE
from app.state import get_state
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE, BASE_REVISION = FINETUNE_BASE


def spearman(a: list[float], b: list[float]) -> float:
    def ranks(x):
        order = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        for rank, i in enumerate(order):
            r[i] = rank
        return r

    ra, rb = ranks(a), ranks(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return cov / (va * vb) if va and vb else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--human-weight", type=int, default=5, help="repeat human-labelled examples N times")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--max-examples", type=int, default=0, help="subsample for quick runs (0 = all)")
    ap.add_argument("--out", default=str(FINETUNED_DIR), help="output dir (the engine loads FINETUNED_DIR)")
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    docs = store.scroll(limit=100_000)
    data = {d["doc_id"]: (d["text"], float(d.get("intensity") or 0)) for d in docs}
    human = get_state().feedback()
    for fb in human:
        data[fb["doc_id"]] = (fb["text"], float(fb["label"]))
    examples = list(data.values()) + [(fb["text"], float(fb["label"])) for fb in human] * (args.human_weight - 1)
    random.shuffle(examples)
    if args.max_examples:
        examples = examples[: args.max_examples]
    split = max(1, int(len(examples) * 0.1))
    dev, train = examples[:split], examples[split:]
    print(f"train={len(train)} dev={len(dev)} human_labels={len(human)}")

    tok = AutoTokenizer.from_pretrained(BASE, revision=BASE_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, revision=BASE_REVISION, num_labels=1)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(train) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / max(1, steps)))
    loss_fn = torch.nn.BCEWithLogitsLoss()

    def predict(batch_texts):
        model.eval()
        out = []
        with torch.inference_mode():
            for i in range(0, len(batch_texts), 64):
                enc = tok(batch_texts[i : i + 64], truncation=True, max_length=args.max_len, padding=True, return_tensors="pt")
                out.extend(torch.sigmoid(model(**enc).logits.squeeze(-1)).tolist())
        return out

    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        random.shuffle(train)
        total = 0.0
        for i in range(0, len(train), args.batch):
            b = train[i : i + args.batch]
            enc = tok([t for t, _ in b], truncation=True, max_length=args.max_len, padding=True, return_tensors="pt")
            y = torch.tensor([lab for _, lab in b], dtype=torch.float)
            loss = loss_fn(model(**enc).logits.squeeze(-1), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            total += loss.item() * len(b)
        preds = predict([t for t, _ in dev])
        gold = [lab for _, lab in dev]
        mae = sum(abs(p - g) for p, g in zip(preds, gold)) / len(dev)
        print(
            f"epoch {ep + 1}: train_loss={total / len(train):.4f} dev_mae={mae:.4f} "
            f"dev_spearman={spearman(preds, gold):.3f} ({time.time() - t0:.0f}s)"
        )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "VERSION").write_text(time.strftime("%Y%m%d%H%M%S"))
    print(f"saved to {out}" + ("; POST /intensity/reload to activate" if out == FINETUNED_DIR else ""))


if __name__ == "__main__":
    main()
