"""Fine-tune Whisper on Hindi speech with a plain PyTorch training loop.

Two modes, so you can compare them (this is the "research" part):
  --mode full : update all ~39M weights of whisper-tiny
  --mode lora : freeze the model, train small low-rank adapters on the
                attention q/v projections (LoRA, Hu et al. 2021, arXiv:2106.09685)

Usage:
    python src/train.py --mode lora
    python src/train.py --mode full
Outputs:
    checkpoints/<run>/            model (full) or adapter (lora)
    results/<run>_log.json        train / validation loss per step (for plots)
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import WhisperForConditionalGeneration, WhisperProcessor, get_linear_schedule_with_warmup

from data import ROOT, Collator, get_device, load_fleurs


@torch.no_grad()
def val_loss(model, loader, device):
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        total += model(**batch).loss.item()
        n += 1
    model.train()
    return total / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["lora", "full"], required=True)
    ap.add_argument("--model", default="openai/whisper-tiny")
    ap.add_argument("--max_train", type=int, default=1500)
    ap.add_argument("--max_val", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=None, help="default: 1e-3 lora, 1e-5 full")
    ap.add_argument("--lora_r", type=int, default=32)
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    run = f"{args.model.split('/')[-1]}-{args.mode}"
    lr = args.lr or (1e-3 if args.mode == "lora" else 1e-5)
    device = get_device()
    print(f"run={run} device={device} lr={lr}")

    processor = WhisperProcessor.from_pretrained(args.model, language="hindi", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(args.model)
    model.generation_config.language = "hi"
    model.generation_config.task = "transcribe"

    if args.mode == "lora":
        from peft import LoraConfig, get_peft_model

        cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                         target_modules=["q_proj", "v_proj"])
        model = get_peft_model(model, cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")
    model.to(device).train()

    print("loading FLEURS Hindi (first run downloads ~1-2 GB)...")
    train = load_fleurs("train", args.max_train, args.seed)
    val = load_fleurs("validation", args.max_val, args.seed)
    collate = Collator(processor)
    train_dl = DataLoader(train, batch_size=args.bs, shuffle=True, collate_fn=collate)
    val_dl = DataLoader(val, batch_size=args.bs, collate_fn=collate)

    steps = args.epochs * math.ceil(len(train) / args.bs)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    log = {"run": run, "mode": args.mode, "lr": lr, "trainable_params": trainable,
           "train": [], "val": [{"step": 0, "loss": val_loss(model, val_dl, device)}]}
    print(f"step 0  val_loss {log['val'][0]['loss']:.3f}")

    step, t0 = 0, time.time()
    for epoch in range(args.epochs):
        for batch in train_dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # avoid exploding gradients
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            log["train"].append({"step": step, "loss": loss.item()})
            if step % args.eval_every == 0 or step == steps:
                v = val_loss(model, val_dl, device)
                log["val"].append({"step": step, "loss": v})
                print(f"epoch {epoch + 1} step {step}/{steps}  train_loss {loss.item():.3f}  "
                      f"val_loss {v:.3f}  ({time.time() - t0:.0f}s)")

    out = ROOT / "checkpoints" / run
    model.save_pretrained(out)          # lora -> only the small adapter; full -> whole model
    processor.save_pretrained(out)
    (ROOT / "results").mkdir(exist_ok=True)
    log["train_seconds"] = round(time.time() - t0)
    (ROOT / "results" / f"{run}_log.json").write_text(json.dumps(log, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
