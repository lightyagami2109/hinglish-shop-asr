"""Text normalisation and evaluation metrics.

Why a custom normaliser?
Whisper's built-in BasicTextNormalizer replaces every Unicode "mark" character
with a space. In Devanagari the vowel signs (matras like ा ि ी) ARE marks, so
"दिखाओ" would turn into "द ख ओ" and WER would be meaningless for Hindi.
This normaliser keeps marks and only strips punctuation / symbols.
"""
from __future__ import annotations

import re
import unicodedata

import jiwer

_DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = text.lower().translate(_DEV_DIGITS)
    text = re.sub(r"(?<=\d),(?=\d)", "", text)          # 2,000 -> 2000
    text = "".join(
        " " if unicodedata.category(c)[0] in "PS" else c  # punctuation / symbols only
        for c in text
    )
    return re.sub(r"\s+", " ", text).strip()


def wer_cer(refs, preds):
    refs = [normalize(r) for r in refs]
    preds = [normalize(p) for p in preds]
    # jiwer can't score an empty reference; drop those pairs
    pairs = [(r, p) for r, p in zip(refs, preds) if r]
    refs, preds = zip(*pairs)
    return {
        "wer": round(100 * jiwer.wer(list(refs), list(preds)), 2),
        "cer": round(100 * jiwer.cer(list(refs), list(preds)), 2),
    }


def price_correct(pred: str, price) -> bool | None:
    """True if the spoken price (e.g. 2000) appears as a number in the prediction."""
    if price is None or str(price).strip() in ("", "nan"):
        return None
    return str(int(float(price))) in re.findall(r"\d+", normalize(pred))


def keywords_correct(pred: str, keywords: str) -> float | None:
    """Fraction of product keywords recognised.

    keywords format: "sneakers/स्नीकर्स|black/ब्लैक"
      '|' separates keywords, '/' separates accepted spellings (Latin or Devanagari).
    """
    if not keywords or str(keywords) == "nan":
        return None
    p = normalize(pred)
    groups = [g for g in str(keywords).split("|") if g.strip()]
    hits = sum(any(normalize(alt) in p for alt in g.split("/")) for g in groups)
    return hits / len(groups)
