# Hinglish Shop ASR: fine-tuning Whisper for Indian voice-shopping queries

Speech recognition models struggle with the way Indians actually talk to shopping apps:
*"mujhe 2000 ke under black sneakers dikhao"*. That one sentence mixes Hindi and English
and includes a brand or product name and a price. If the transcript gets the price or the
product wrong, the whole shopping search fails.

This project:
1. measures how badly an off-the-shelf **Whisper-tiny** model does on Hindi speech and on a
   self-recorded test set of **Hinglish shopping queries**
2. **fine-tunes** it in PyTorch two ways, **full fine-tuning** vs **LoRA**
   ([Hu et al., 2021](https://arxiv.org/abs/2106.09685)), and compares them
3. evaluates with **WER, CER**, and two shopping-specific metrics: **price accuracy** and
   **product keyword recall**

## Status

Work in progress. The pipeline is written; the training runs and results come next.

- [x] Data pipeline: FLEURS Hindi for training, self-recorded Hinglish shopping queries for testing
- [x] Audio preprocessing: 16 kHz resampling, log-mel features
- [x] PyTorch training loop with two modes: full fine-tuning and LoRA
- [x] Evaluation: WER, CER, price accuracy, product keyword recall
- [x] Devanagari-safe text normaliser (see below)
- [ ] Record the Hinglish shopping test set
- [ ] Baseline, LoRA and full fine-tuning runs
- [ ] Results table, loss curves and error analysis

## Results

Not available yet. This table will be filled from `results/results_table.md` (written by
`python src/plot.py`) after the first training runs.

| Model | FLEURS-hi WER | FLEURS-hi CER | Shopping WER | Shopping CER | Price acc. | Keyword recall |
|---|---|---|---|---|---|---|
| baseline (whisper-tiny) | – | – | – | – | – | – |
| LoRA | – | – | – | – | – | – |
| full fine-tune | – | – | – | – | – | – |

## Project layout

```
data/queries.csv          40 Hinglish shopping queries: what to say, reference transcript, price, keywords
src/record_queries.py     record your own test set from the mic (16 kHz mono wav)
src/data.py               load FLEURS Hindi + your recordings, build log-mel features and labels
src/train.py              PyTorch training loop, --mode full | lora, logs train/val loss
src/evaluate.py           WER / CER / price accuracy / keyword recall, saves predictions
src/metrics.py            Devanagari-safe text normaliser + metrics
src/plot.py               loss curves, WER bar chart, results table
```

## How to run (MacBook M1/M2/M3)

Needs about **6 GB** of free disk space and Python 3.9–3.12.

```bash
cd ~/Desktop/hinglish-shop-asr
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTORCH_ENABLE_MPS_FALLBACK=1     # lets any op the Mac GPU lacks fall back to CPU

# 1. Record your test set (~10 min). A friend recording too makes it stronger.
python src/record_queries.py --speaker anshman

# 2. Baseline: how good is Whisper before training?
python src/evaluate.py --model openai/whisper-tiny --name baseline

# 3. Fine-tune (start with LoRA, it's the faster one)
python src/train.py --mode lora
python src/evaluate.py --model checkpoints/whisper-tiny-lora --name lora

python src/train.py --mode full
python src/evaluate.py --model checkpoints/whisper-tiny-full --name full

# 4. Plots + table
python src/plot.py
```

Short on time? Use `python src/train.py --mode lora --max_train 800 --epochs 2`.

## What each step does, and why

- **Data.** FLEURS (Google) has read Hindi sentences with transcripts. I train on it. My own
  recordings are used **only for testing**, so the shopping score is an honest look at speech
  the model never saw.
- **Audio processing.** Audio is resampled to 16 kHz, which Whisper requires. It is then turned
  into an 80-band **log-mel spectrogram** (30 s window), the "image" of sound that the
  Whisper encoder reads.
- **Labels.** Transcripts become token ids with Whisper's prefix tokens (Hindi, transcribe).
  Padding is set to `-100` so the cross-entropy loss ignores it.
- **Full fine-tuning vs LoRA.** Full fine-tuning updates all ~39M weights. LoRA freezes them
  and learns small low-rank matrices added to the attention query/value projections, about
  1–2% of the parameters. That means less memory, smaller checkpoints, and less forgetting
  of what the model already knew.
- **Monitoring.** Training loss is logged every step and validation loss every 50 steps.
  If validation loss goes up while training loss keeps going down, the model is overfitting.
- **Evaluation.** WER (word error rate) and CER (character error rate). CER matters for Hindi
  because a single wrong matra makes the whole word count as wrong in WER. Price accuracy and
  keyword recall measure what a shopping app actually needs.

### A gotcha I found: normalisation breaks Hindi WER

Whisper's standard `BasicTextNormalizer` replaces all Unicode *mark* characters with spaces.
In Devanagari, the vowel signs (ा ि ी ो) are marks, so `दिखाओ` becomes `द ख ओ`, and WER
numbers computed that way are wrong. `src/metrics.py` uses a normaliser that keeps marks and
only strips punctuation. It also converts Devanagari digits (२०००) to 2000 so price matching works.

## Error analysis (after the runs)

`src/evaluate.py` saves every prediction to `results/*_predictions.csv`. Questions this
section will answer: Are English brand names written in Latin or Devanagari? Are spoken
prices like "do hazaar" written as words instead of 2000? Are short queries cut off?

## Next steps

- Add a slice of shopping-style audio to training and measure the gain on held-out speakers
- Try whisper-base / whisper-small, and LoRA ranks 8 / 16 / 32
- Normalise spoken numbers ("do hazaar" -> 2000) before matching prices
