"""Publication figures for the MRI-to-Insight manuscript.

All numeric charts are redrawn from saved evaluation JSON. Grad-CAM panels
are the original experimental overlays. The architecture figure is an
explanatory diagram of the implemented modules, not an experimental result.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "manuscript_q1" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

NAVY = "#1F4E79"
TEAL = "#0F6E6E"
ORANGE = "#C65D12"
SLATE = "#4A5568"
LIGHT = "#E8EEF4"


def _save(fig, name: str) -> None:
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def fig_architecture() -> None:
    fig, ax = plt.subplots(figsize=(8.2, 7.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10.2)
    ax.axis("off")
    boxes = [
        (8.55, NAVY, "MRI slice upload\n(+ optional clinical note)", "white"),
        (7.15, "#2E75B6", "Preprocessing\nRGB, 224 x 224, ImageNet normalization", "white"),
        (5.75, TEAL, "ResNet-18 classifier\nImageNet initialization, 4-class head", "white"),
        (4.35, "#3D6B4F", "Predicted class + softmax confidence\nGrad-CAM on layer4 (predicted class)", "white"),
        (2.95, "#5B4B8A", "MiniLM + FAISS retrieval\n20 curated passages, top-k = 4, class-prioritized", "white"),
        (1.35, ORANGE, "Structured report\nHosted LLM or offline template\nFindings, interpretation, next steps, sources, disclaimer", "white"),
    ]
    for y, color, text, tc in boxes:
        ax.add_patch(
            plt.Rectangle((1.1, y), 7.8, 0.95, facecolor=color, edgecolor="none", joinstyle="round")
        )
        ax.text(5.0, y + 0.47, text, ha="center", va="center", color=tc, fontsize=10.5, linespacing=1.25)
    for y0, y1 in [(8.50, 8.15), (7.10, 6.75), (5.70, 5.35), (4.30, 3.95), (2.90, 2.55)]:
        ax.annotate(
            "",
            xy=(5.0, y1),
            xytext=(5.0, y0),
            arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=1.4),
        )
    ax.text(
        5.0,
        9.85,
        "Explanatory diagram of the implemented pipeline",
        ha="center",
        va="center",
        fontsize=13,
        color=NAVY,
        fontweight="bold",
    )
    ax.text(
        5.0,
        9.45,
        "Sequential modules. The report generator does not receive MRI pixels.",
        ha="center",
        va="center",
        fontsize=9,
        color=SLATE,
    )
    _save(fig, "fig01_architecture.png")


def fig_training() -> None:
    hist = json.loads((ROOT / "reports" / "classifier" / "train_history.json").read_text(encoding="utf-8"))
    ft = json.loads((ROOT / "reports" / "classifier" / "finetune_glioma_history.json").read_text(encoding="utf-8"))
    ep = [r["epoch"] for r in hist["history"]]
    tr = [100 * r["train_acc"] for r in hist["history"]]
    va = [100 * r["val_acc"] for r in hist["history"]]
    ft_ep = [8 + r["epoch"] for r in ft["history"]]
    ft_tr = [100 * r["train_acc"] for r in ft["history"]]
    ft_va = [100 * r["val_acc"] for r in ft["history"]]

    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.plot(ep, tr, color=NAVY, marker="o", label="Primary training accuracy")
    ax.plot(ep, va, color=TEAL, marker="s", label="Primary validation accuracy")
    ax.plot(ft_ep, ft_tr, color=NAVY, marker="o", linestyle="--", label="Continuation training accuracy")
    ax.plot(ft_ep, ft_va, color=TEAL, marker="s", linestyle="--", label="Continuation validation accuracy")
    ax.axvline(8.5, color="#B0B7C3", lw=1)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(70, 101.5)
    ax.set_xticks(list(range(1, 13)))
    ax.legend(
        frameon=False,
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
    )
    ax.set_title("Validation-monitored training of the retained classifier")
    fig.tight_layout()
    _save(fig, "fig02_training_accuracy.png")


def fig_confusion() -> None:
    m = json.loads((ROOT / "reports" / "classifier" / "extended_metrics.json").read_text(encoding="utf-8"))
    cm = np.array(m["confusion_matrix"], dtype=float)
    labels = ["Glioma", "Meningioma", "No tumor", "Pituitary"]
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(4), labels, rotation=20, ha="right")
    ax.set_yticks(range(4), labels)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Reference class")
    ax.set_title("Held-out test confusion matrix (N = 1,600)")
    for i in range(4):
        for j in range(4):
            val = int(cm[i, j])
            ax.text(j, i, str(val), ha="center", va="center", color="white" if cm[i, j] > 200 else NAVY, fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#D0D5DD")
    _save(fig, "fig03_confusion_matrix.png")


def fig_class_metrics() -> None:
    m = json.loads((ROOT / "reports" / "workingmodel_scores" / "workingmodel_scores.json").read_text(encoding="utf-8"))
    names = ["Glioma", "Meningioma", "No tumor", "Pituitary"]
    keys = ["glioma", "meningioma", "notumor", "pituitary"]
    prec = [100 * m["per_class"][k]["precision"] for k in keys]
    rec = [100 * m["per_class"][k]["recall"] for k in keys]
    f1 = [100 * m["per_class"][k]["f1"] for k in keys]
    spec = [100 * m["per_class"][k]["specificity"] for k in keys]
    x = np.arange(len(names))
    w = 0.18
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    ax.bar(x - 1.5 * w, prec, w, label="Precision", color=NAVY)
    ax.bar(x - 0.5 * w, rec, w, label="Recall", color=TEAL)
    ax.bar(x + 0.5 * w, f1, w, label="F1-score", color="#7BA3C9")
    ax.bar(x + 1.5 * w, spec, w, label="Specificity", color=ORANGE)
    ax.set_xticks(x, names)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 112)
    ax.legend(frameon=False, ncol=4, fontsize=8, loc="upper center")
    ax.set_title("Class-wise test performance of the retained checkpoint")
    _save(fig, "fig04_class_metrics.png")


def fig_ablation() -> None:
    data = json.loads((ROOT / "reports" / "ablation" / "ablation_results.json").read_text(encoding="utf-8"))
    rows = data["classifier"]
    # Order by accuracy descending for readability, but keep proposed highlighted.
    labels = [r["title"].replace("Without ", "No ").replace(" initialization", "") for r in rows]
    acc = [100 * r["accuracy"] for r in rows]
    colors = [ORANGE if r["id"] == "no_pretrain" else (NAVY if r["id"] == "proposed" else "#5B8DB8") for r in rows]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    y = np.arange(len(labels))[::-1]
    ax.barh(y, acc, color=colors)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Test accuracy (%)")
    ax.set_xlim(0, 100)
    for yi, a in zip(y, acc):
        ax.text(a + 0.6, yi, f"{a:.1f}", va="center", fontsize=9, color=SLATE)
    ax.set_title("Matched-budget ablation (4 epochs, 30% of Training, N = 1,600)")
    _save(fig, "fig05_ablation_accuracy.png")


def fig_grounding() -> None:
    data = json.loads((ROOT / "reports" / "ablation" / "ablation_results.json").read_text(encoding="utf-8"))
    per = data["grounding"]["per_class"]
    labels = [r["class_id"] for r in per]
    with_s = [r["sources_with_rag"] for r in per]
    without_s = [r["sources_without_rag"] for r in per]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.barh(y + 0.16, with_s, 0.32, label="With retrieved passages", color=NAVY)
    ax.barh(y - 0.16, without_s, 0.32, label="Empty retrieval list", color=ORANGE)
    ax.set_yticks(y, [x.capitalize() if x != "notumor" else "No tumor" for x in labels])
    ax.set_xlabel("Source URLs listed in the offline report")
    ax.set_xlim(0, 16)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("Offline report source listing depends on retrieval")
    _save(fig, "fig06_grounding_sources.png")


def fig_gradcam() -> None:
    folder = ROOT / "reports" / "classifier" / "gradcam_samples"
    files = [
        ("glioma_pred-glioma_0.364.png", "Glioma, correct\nsoftmax 0.364"),
        ("meningioma_pred-meningioma_0.972.png", "Meningioma, correct\nsoftmax 0.972"),
        ("notumor_pred-notumor_0.902.png", "No tumor, correct\nsoftmax 0.902"),
        ("pituitary_pred-pituitary_0.915.png", "Pituitary, correct\nsoftmax 0.915"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(10.8, 3.5))
    for ax, (name, title) in zip(axes, files):
        im = Image.open(folder / name).convert("RGB")
        ax.imshow(np.array(im))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle("Saved Grad-CAM overlays for four reference-matched examples", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    _save(fig, "fig07_gradcam_examples.png")


def fig_roc_copy() -> None:
    src = ROOT / "reports" / "workingmodel_scores" / "06_roc_curves.png"
    dest = OUT / "fig08_roc_curves.png"
    dest.write_bytes(src.read_bytes())
    print("wrote", dest.name)


def main() -> None:
    fig_architecture()
    fig_training()
    fig_confusion()
    fig_class_metrics()
    fig_ablation()
    fig_grounding()
    fig_gradcam()
    fig_roc_copy()


if __name__ == "__main__":
    main()
