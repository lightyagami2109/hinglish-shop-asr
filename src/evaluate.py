"""Evaluate a Whisper model on FLEURS Hindi test + your own shopping queries.

Usage:
    python src/evaluate.py --model openai/whisper-tiny --name baseline
    python src/evaluate.py --model checkpoints/whisper-tiny-lora --name lora
    python src/evaluate.py --model checkpoints/whisper-tiny-full --name full
Outputs:
    results/<name>_metrics.json
    results/<name>_predictions.csv   (look at these for error analysis!)
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from data import ROOT, SR, get_device, load_fleurs, load_my_queries
from metrics import keywords_correct, price_correct, wer_cer


def load_model(path: str):
    p = Path(path)
    if (p / "adapter_config.json").exists():     # a LoRA adapter: load base, attach, merge
        from peft import PeftConfig, PeftModel

        base_id = PeftConfig.from_pretrained(p).base_model_name_or_path
        model = WhisperForConditionalGeneration.from_pretrained(base_id)
        model = PeftModel.from_pretrained(model, p).merge_and_unload()
        processor = WhisperProcessor.from_pretrained(p)
    else:
        model = WhisperForConditionalGeneration.from_pretrained(path)
        processor = WhisperProcessor.from_pretrained(path, language="hindi", task="transcribe")
    return model, processor


@torch.no_grad()
def transcribe(model, processor, examples, device, bs):
    preds = []
    for i in range(0, len(examples), bs):
        chunk = examples[i:i + bs]
        feats = processor.feature_extractor([e["audio"] for e in chunk], sampling_rate=SR,
                                            return_tensors="pt").input_features.to(device)
        ids = model.generate(feats, language="hi", task="transcribe", max_new_tokens=225)
        preds += processor.batch_decode(ids, skip_special_tokens=True)
        print(f"  {min(i + bs, len(examples))}/{len(examples)}", end="\r")
    print()
    return [p.strip() for p in preds]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--fleurs_max", type=int, default=300)
    ap.add_argument("--bs", type=int, default=16)
    args = ap.parse_args()

    device = get_device()
    model, processor = load_model(args.model)
    model.to(device).eval()
    results, rows = {"name": args.name, "model": args.model}, []

    print("FLEURS Hindi test...")
    fleurs = load_fleurs("test", args.fleurs_max)
    preds = transcribe(model, processor, fleurs, device, args.bs)
    results["fleurs_hi"] = wer_cer([e["text"] for e in fleurs], preds) | {"n": len(fleurs)}
    rows += [{"set": "fleurs", "ref": e["text"], "pred": p} for e, p in zip(fleurs, preds)]

    mine = load_my_queries()
    if mine:
        print("Your Hinglish shopping queries...")
        preds = transcribe(model, processor, mine, device, args.bs)
        prices = [price_correct(p, e["price"]) for e, p in zip(mine, preds)]
        kws = [keywords_correct(p, e["keywords"]) for e, p in zip(mine, preds)]
        prices = [x for x in prices if x is not None]
        kws = [x for x in kws if x is not None]
        results["shopping_queries"] = wer_cer([e["text"] for e in mine], preds) | {
            "price_accuracy": round(100 * sum(prices) / len(prices), 1) if prices else None,
            "keyword_recall": round(100 * sum(kws) / len(kws), 1) if kws else None,
            "n": len(mine),
        }
        rows += [{"set": "shopping", "file": e["file"], "ref": e["text"], "pred": p}
                 for e, p in zip(mine, preds)]
    else:
        print("(no recordings in data/my_queries yet - run src/record_queries.py)")

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / f"{args.name}_metrics.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))
    pd.DataFrame(rows).to_csv(out / f"{args.name}_predictions.csv", index=False)
    print(json.dumps(results, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
