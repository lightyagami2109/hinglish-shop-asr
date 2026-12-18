"""Loading the two datasets and turning audio into model inputs.

- FLEURS Hindi (google/fleurs, config hi_in): read Hindi speech, used to TRAIN
  and as a general Hindi test set.
- Your own Hinglish shopping queries: used ONLY as a TEST set, so the result
  honestly shows how the model does on Zave-style speech it never trained on.
"""
from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch

SR = 16_000
ROOT = Path(__file__).resolve().parents[1]


def load_fleurs(split: str, max_samples: int | None = None, seed: int = 42):
    """Returns a list of {"audio": np.ndarray (16 kHz), "text": str}."""
    from datasets import load_dataset

    ds = load_dataset("google/fleurs", "hi_in", split=split, trust_remote_code=True)
    ds = ds.shuffle(seed=seed)
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))
    out = []
    for ex in ds:
        audio = np.asarray(ex["audio"]["array"], dtype=np.float32)
        if ex["audio"]["sampling_rate"] != SR:
            audio = librosa.resample(audio, orig_sr=ex["audio"]["sampling_rate"], target_sr=SR)
        out.append({"audio": audio, "text": ex["transcription"]})
    return out


def load_my_queries():
    """Returns a list of dicts with audio, text, price, keywords, file."""
    meta = ROOT / "data" / "my_queries" / "metadata.csv"
    if not meta.exists():
        return []
    df = pd.read_csv(meta, dtype=str).fillna("")
    out = []
    for _, r in df.iterrows():
        audio, sr = sf.read(ROOT / "data" / "my_queries" / r.file, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != SR:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
        out.append({"audio": audio, "text": r.text, "price": r.price,
                    "keywords": r.keywords, "file": r.file})
    return out


class Collator:
    """Turns a batch of examples into padded tensors.

    input_features: log-mel spectrogram (80 x 3000) computed by WhisperFeatureExtractor
    labels: token ids of the transcript; padding is set to -100 so the loss ignores it.
    """

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, batch):
        feats = self.processor.feature_extractor(
            [b["audio"] for b in batch], sampling_rate=SR, return_tensors="pt"
        ).input_features
        tok = self.processor.tokenizer([b["text"] for b in batch], padding=True, return_tensors="pt")
        labels = tok.input_ids.masked_fill(tok.attention_mask.ne(1), -100)
        # The model adds <|startoftranscript|> itself when it shifts labels right,
        # so drop it here if the tokenizer already put it at the front.
        start = self.processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
        if (labels[:, 0] == start).all():
            labels = labels[:, 1:]
        return {"input_features": feats, "labels": labels}


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")   # Apple Silicon GPU
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
