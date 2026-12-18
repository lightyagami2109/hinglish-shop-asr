"""Record your own Hinglish shopping queries -> data/my_queries/

Usage:
    python src/record_queries.py --speaker anshman
    python src/record_queries.py --speaker friend1 --seconds 6

For each query it shows what to say, waits for Enter, records, and saves a
16 kHz mono .wav. Press 'r' + Enter to redo the last one, 's' + Enter to skip.
(macOS will ask for microphone permission for Terminal the first time.)
"""
import argparse
import csv
from pathlib import Path

import pandas as pd
import sounddevice as sd
import soundfile as sf

SR = 16_000  # Whisper expects 16 kHz audio
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "my_queries"


def record(seconds: float):
    audio = sd.rec(int(seconds * SR), samplerate=SR, channels=1, dtype="float32")
    sd.wait()
    return audio[:, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speaker", required=True)
    ap.add_argument("--seconds", type=float, default=5.0)
    args = ap.parse_args()

    queries = pd.read_csv(ROOT / "data" / "queries.csv", dtype=str).fillna("")
    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    meta_path = OUT / "metadata.csv"
    new_file = not meta_path.exists()

    with open(meta_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["file", "id", "speaker", "text", "price", "keywords"])
        for _, q in queries.iterrows():
            while True:
                cmd = input(f"\n[{q.id}] Say: \"{q.say_this}\"  (Enter=record, s=skip) ").strip()
                if cmd == "s":
                    break
                print("  recording...")
                audio = record(args.seconds)
                if input("  saved? Enter=keep, r=redo ").strip() == "r":
                    continue
                rel = f"clips/{q.id}_{args.speaker}.wav"
                sf.write(OUT / rel, audio, SR)
                w.writerow([rel, q.id, args.speaker, q.text, q.price, q.keywords])
                f.flush()
                break
    print(f"\nDone. Metadata: {meta_path}")


if __name__ == "__main__":
    main()
