"""K1: fine-tune Smart Turn v3.2 on Train-auto, select the checkpoint on Ext-dev.

    python -m k1.train --train data/train_auto/train.jsonl --out runs/k1 --epochs 3
    python -m k1.train --train data/train_auto/train.jsonl --out runs/k1_t1t2 --kinds t1,t2   # source ablation
    python -m k1.train --train data/train_auto/train.jsonl --out runs/k1_25 --frac 0.25        # data-size curve

Training samples mimic the evaluator: for a silence span, the model sees the
last 8 s of audio up to (span start + tau), tau on the 0.1 s query grid (<= 3.5 s);
label 1 for the eot span, 0 for hold spans. Each epoch draws --queries-per-span
fresh taus per span.

Distillation (--distill a): the target becomes a*teacher + (1-a)*label, where the
teacher is the frozen original Smart Turn. Without it, training on synthetic data
alone made Ext-dev worse (731 -> 805-819 ms Lat@5% at lr 2e-5): the model forgets
the real-speech cues it already had. The teacher keeps it close to G1 while the
synthetic labels push it to wait through long pauses.

Model selection (docs/proposal_v3.md): every --eval-every epochs the model is
run on Ext-dev through the real evaluator metrics; the checkpoint with the best
Ext-dev Lat@5% (then Lat@10%) is kept and exported to ONNX. Train-auto dev loss
is logged but never used for selection. Ext-test is never touched here.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

from evaluator.data import load_audio_16k, load_turns
from evaluator.metrics import SpanSet, evaluate
from evaluator.run import MAX_QUERY_S, STEP, query_times

from .model import SmartTurnV3

SR = 16000
WIN = 8 * SR
_FE = None


def features(batch: np.ndarray) -> torch.Tensor:
    """[B, 128000] float32 (already left-padded) -> [B, 80, 800], identical to the inference path."""
    global _FE
    if _FE is None:
        from transformers import WhisperFeatureExtractor
        _FE = WhisperFeatureExtractor(chunk_length=8)
    b = torch.from_numpy(batch)
    b = (b - b.mean(1, keepdim=True)) / torch.sqrt(b.var(1, keepdim=True, unbiased=False) + 1e-7)
    return torch.from_numpy(np.asarray(_FE._torch_extract_fbank_features(b.numpy(), "cpu"), dtype=np.float32))


def window(audio: np.ndarray, t: float) -> np.ndarray:
    end = min(len(audio), int(np.floor(t * SR + 1e-6)))
    x = audio[max(0, end - WIN):end]
    return np.pad(x, (WIN - len(x), 0)) if len(x) < WIN else x


# ---------------------------------------------------------------- training data
def load_train_spans(paths: list[Path], kinds: set[str] | None, frac: float, seed: int):
    """-> list of (audio_path, span_start, span_dur, label) and per-turn info."""
    rows = []
    for p in paths:
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                r["_dir"] = p.parent
                rows.append(r)
    if kinds:
        rows = [r for r in rows if r.get("kind") in kinds]
    rng = random.Random(seed)
    rng.shuffle(rows)
    rows = rows[: max(1, int(round(len(rows) * frac)))]
    spans = []
    for r in rows:
        for s in r["silence_spans"]:
            dur = s["end"] - s["start"]
            if dur >= 0.1 - 1e-9:
                spans.append((str(r["_dir"] / r["audio_path"]), s["start"], dur, 1 if s["label"] == "eot" else 0))
    return rows, spans


class SpanQueries(Dataset):
    """One item = one (span, tau) query; resample() draws new taus each epoch."""

    def __init__(self, spans, k: int, seed: int):
        self.spans, self.k, self.rng = spans, k, np.random.default_rng(seed)
        self.items: list[tuple[int, float]] = []
        self.resample()

    def resample(self):
        items = []
        for i, (_, _, dur, _) in enumerate(self.spans):
            n = int(np.floor(min(dur, MAX_QUERY_S) / STEP + 1e-9)) + 1
            for j in self.rng.choice(n, size=min(self.k, n), replace=False):
                items.append((i, round(j * STEP, 6)))
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        i, tau = self.items[idx]
        path, start, _, label = self.spans[i]
        t = start + tau
        info = sf.info(path)
        end = min(info.frames, int(np.floor(t * SR + 1e-6)))
        x, _ = sf.read(path, start=max(0, end - WIN), stop=end, dtype="float32", always_2d=True)
        x = x.mean(1)
        if len(x) < WIN:
            x = np.pad(x, (WIN - len(x), 0))
        return x.astype(np.float32), np.float32(label)


def collate(batch):
    xs = np.stack([b[0] for b in batch])
    return features(xs), torch.tensor([b[1] for b in batch])


# ---------------------------------------------------------------- Ext-dev evaluation
class ExtEval:
    """Runs the model on every evaluator query of an annotation file and scores it."""

    def __init__(self, annotations: Path, audio_dir: Path, batch: int = 64):
        self.turns = load_turns(annotations, audio_dir)
        self.batch = batch
        self.queries = []  # (turn_idx, span_idx, rel)
        self.audio = []
        for k, turn in enumerate(self.turns):
            self.audio.append(load_audio_16k(turn.audio_path))
            for s in turn.spans:
                for rel in query_times(s):
                    self.queries.append((k, s.index, rel))
        print(f"eval set {annotations}: {len(self.turns)} turns, {len(self.queries)} queries")

    @torch.no_grad()
    def scores(self, model, device) -> dict:
        model.eval()
        probs = np.zeros(len(self.queries), dtype=np.float32)
        span_of = {(k, s.index): s for k, t in enumerate(self.turns) for s in t.spans}
        for b0 in range(0, len(self.queries), self.batch):
            chunk = self.queries[b0:b0 + self.batch]
            xs = np.stack([window(self.audio[k], span_of[(k, si)].start + rel) for k, si, rel in chunk])
            probs[b0:b0 + len(chunk)] = torch.sigmoid(model(features(xs).to(device))).float().cpu().numpy()
        out: dict = {}
        for (k, si, rel), p in zip(self.queries, probs):
            s = span_of[(k, si)]
            r = out.setdefault((self.turns[k].turn_id, si), {"turn_id": self.turns[k].turn_id, "span_index": si,
                                                              "label": s.label, "start": s.start, "end": s.end,
                                                              "ts": [], "p": []})
            r["ts"].append(rel)
            r["p"].append(float(p))
        return out

    def evaluate(self, model, device) -> tuple[dict, dict]:
        sc = self.scores(model, device)
        rep = evaluate(SpanSet.build(self.turns, sc), n_boot=0)
        return rep, sc


def export_onnx(model: SmartTurnV3, path: Path):
    class Wrap(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_features):
            return torch.sigmoid(self.inner(input_features)).reshape(-1, 1)

    m = Wrap(model.cpu().eval())
    torch.onnx.export(m, (torch.zeros(1, 80, 800),), str(path), input_names=["input_features"],
                      output_names=["probs"], dynamic_axes={"input_features": {0: "batch"}, "probs": {0: "batch"}},
                      opset_version=17, dynamo=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, nargs="+", required=True)
    ap.add_argument("--select", type=Path, default=Path("data/ext_ko/dev.jsonl"), help="Ext-dev annotations")
    ap.add_argument("--select-audio", type=Path, default=Path("data/ext_ko/audio"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--kinds", help="comma list, e.g. t1,t2 (default: all)")
    ap.add_argument("--frac", type=float, default=1.0, help="fraction of training turns (data-size curve)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--queries-per-span", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--evals-per-epoch", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base", default="smart-turn-v3.2-gpu.onnx", help="fp32 ONNX weights to start from")
    ap.add_argument("--device", default=None)
    ap.add_argument("--distill", type=float, default=0.0, help="weight of the frozen G1 teacher in the target (0-1)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import hf_hub_download
    base_path = hf_hub_download("pipecat-ai/smart-turn-v3", args.base)
    model = SmartTurnV3.from_onnx(base_path).to(device)
    teacher = None
    if args.distill > 0:
        teacher = SmartTurnV3.from_onnx(base_path).to(device).eval()
        for p_ in teacher.parameters():
            p_.requires_grad_(False)

    kinds = set(args.kinds.split(",")) if args.kinds else None
    rows, spans = load_train_spans(args.train, kinds, args.frac, args.seed)
    n_pos = sum(s[3] for s in spans)
    print(f"train: {len(rows)} turns, {len(spans)} spans ({n_pos} eot / {len(spans) - n_pos} hold), device {device}")
    ds = SpanQueries(spans, args.queries_per_span, args.seed)
    dl_kw = dict(batch_size=args.batch, shuffle=True, collate_fn=collate, num_workers=args.workers,
                 drop_last=True, persistent_workers=False)
    steps_per_epoch = len(ds) // args.batch
    total = steps_per_epoch * args.epochs
    eval_at = {int(round(steps_per_epoch * (e + i / args.evals_per_epoch)))
               for e in range(args.epochs) for i in range(1, args.evals_per_epoch + 1)}

    # class balance over queries: eot spans contribute as many queries as holds of similar length
    pos_q = sum(min(args.queries_per_span, int(min(s[2], MAX_QUERY_S) / STEP) + 1) for s in spans if s[3])
    neg_q = sum(min(args.queries_per_span, int(min(s[2], MAX_QUERY_S) / STEP) + 1) for s in spans if not s[3])
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg_q / max(pos_q, 1), device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warm = max(1, int(total * args.warmup))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    ext = ExtEval(args.select, args.select_audio)
    log = open(args.out / "log.jsonl", "w", encoding="utf-8")

    def do_eval(step, epoch):
        rep, sc = ext.evaluate(model, device)
        m = rep["metrics"]
        rec = {"step": step, "epoch": round(epoch, 3), **{k: m[k] for k in m}, "policy": rep["policies"]["lat@5%"]}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"  [eval step {step}] Ext-dev Lat@5% {m['lat@5%']}  Lat@10% {m['lat@10%']}  "
              f"FCR@300 {m['fcr@300ms']:.3f}  FCR@600 {m['fcr@600ms']:.3f}", flush=True)
        return rec, sc

    best, _ = do_eval(0, 0.0)  # = the untouched G1 model (fp32)
    best_key = (best["lat@5%"] if best["lat@5%"] is not None else 9, best["lat@10%"] or 9)
    best["step"] = 0
    torch.save(model.state_dict(), args.out / "best.pt")

    step, t0 = 0, time.time()
    for epoch in range(args.epochs):
        if epoch:
            ds.resample()
        model.train()
        run_loss = 0.0
        for xb, yb in DataLoader(ds, **dl_kw):
            xb, yb = xb.to(device), yb.to(device)
            if teacher is not None:
                with torch.no_grad():
                    yb = args.distill * torch.sigmoid(teacher(xb)) + (1 - args.distill) * yb
            loss = loss_fn(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            run_loss += loss.item()
            if step % 50 == 0:
                print(f"epoch {epoch} step {step}/{total} loss {run_loss / 50:.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
                run_loss = 0.0
            if step in eval_at:
                rec, _ = do_eval(step, step / steps_per_epoch)
                torch.save(model.state_dict(), args.out / f"ckpt_{step}.pt")  # kept for analysis only
                key = (rec["lat@5%"] if rec["lat@5%"] is not None else 9, rec["lat@10%"] or 9)
                if key < best_key:
                    best, best_key = rec, key
                    torch.save(model.state_dict(), args.out / "best.pt")
                    print("    -> new best", flush=True)
                model.train()

    model.load_state_dict(torch.load(args.out / "best.pt", map_location="cpu"))
    export_onnx(model, args.out / "k1.onnx")
    summary = {"best": best, "args": {k: str(v) for k, v in vars(args).items()}, "n_train_turns": len(rows),
               "n_train_spans": len(spans), "train_seconds": round(time.time() - t0)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"best Ext-dev checkpoint: step {best['step']} Lat@5% {best['lat@5%']} -> {args.out / 'k1.onnx'}")


if __name__ == "__main__":
    main()
