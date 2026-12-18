"""Make loss-curve plots and a results table from results/.

Usage:
    python src/plot.py
Outputs:
    results/loss_curves.png
    results/wer_comparison.png
    results/results_table.md   (paste into your README)
"""
import json

import matplotlib.pyplot as plt

from data import ROOT

RES = ROOT / "results"


def loss_curves():
    logs = [json.loads(p.read_text()) for p in sorted(RES.glob("*_log.json"))]
    if not logs:
        return
    fig, axes = plt.subplots(1, len(logs), figsize=(6 * len(logs), 4), squeeze=False)
    for ax, log in zip(axes[0], logs):
        tr = log["train"]
        k = 10  # moving average so the noisy per-batch loss is readable
        smooth = [sum(x["loss"] for x in tr[max(0, i - k):i + 1]) / len(tr[max(0, i - k):i + 1])
                  for i in range(len(tr))]
        ax.plot([x["step"] for x in tr], smooth, label="train (smoothed)")
        ax.plot([x["step"] for x in log["val"]], [x["loss"] for x in log["val"]], "o-", label="validation")
        ax.set_title(f"{log['run']}  ({log['trainable_params']:,} trainable params)")
        ax.set_xlabel("step")
        ax.set_ylabel("cross-entropy loss")
        ax.legend()
    fig.tight_layout()
    fig.savefig(RES / "loss_curves.png", dpi=150)


def comparison():
    ms = [json.loads(p.read_text()) for p in sorted(RES.glob("*_metrics.json"))]
    if not ms:
        return
    order = {"baseline": 0, "lora": 1, "full": 2}
    ms.sort(key=lambda m: order.get(m["name"], 9))

    lines = ["| Model | FLEURS-hi WER | FLEURS-hi CER | Shopping WER | Shopping CER | Price acc. | Keyword recall |",
             "|---|---|---|---|---|---|---|"]
    for m in ms:
        f, s = m.get("fleurs_hi", {}), m.get("shopping_queries", {})
        lines.append(f"| {m['name']} | {f.get('wer', '-')} | {f.get('cer', '-')} | {s.get('wer', '-')} | "
                     f"{s.get('cer', '-')} | {s.get('price_accuracy', '-')} | {s.get('keyword_recall', '-')} |")
    (RES / "results_table.md").write_text("\n".join(lines) + "\n\n(WER/CER: lower is better; accuracy/recall: higher is better, all in %)\n")
    print("\n".join(lines))

    sets = [("fleurs_hi", "FLEURS Hindi"), ("shopping_queries", "Hinglish shopping")]
    fig, ax = plt.subplots(figsize=(7, 4))
    w = 0.8 / len(ms)
    for i, m in enumerate(ms):
        vals = [m.get(k, {}).get("wer", 0) for k, _ in sets]
        ax.bar([j + i * w for j in range(len(sets))], vals, w, label=m["name"])
    ax.set_xticks([j + w * (len(ms) - 1) / 2 for j in range(len(sets))], [n for _, n in sets])
    ax.set_ylabel("WER % (lower is better)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RES / "wer_comparison.png", dpi=150)


if __name__ == "__main__":
    loss_curves()
    comparison()
    print(f"saved plots + table in {RES}")
