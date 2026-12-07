import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (auc, confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)
from torch.utils.data import DataLoader


@torch.no_grad()
def predict(model, ds, batch_size, device):
    model.to(device).eval()
    loader = DataLoader(ds, batch_size=batch_size * 4, shuffle=False, num_workers=0)
    ys, probs = [], []
    for xb, yb in loader:
        probs.append(torch.softmax(model(xb.to(device)), dim=1).cpu())
        ys.append(yb)
    model.train()
    probs = torch.cat(probs).numpy()
    return torch.cat(ys).numpy(), probs.argmax(1), probs


def per_class_metrics(y_true, y_pred, class_names):
    rows = []
    for c, name in enumerate(class_names):
        t, p = (y_true == c), (y_pred == c)
        tp, tn = np.sum(t & p), np.sum(~t & ~p)
        fp, fn = np.sum(~t & p), np.sum(t & ~p)
        acc = (tp + tn) / max(tp + tn + fp + fn, 1)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        auc_s = roc_auc_score(t, p) if 0 < t.sum() < len(t) else np.nan
        rows.append([name, acc, prec, rec, f1, auc_s])
    df = pd.DataFrame(rows, columns=["Class", "Accuracy", "Precision", "Recall",
                                     "F-Measure", "AUC Score"])
    avg = df.iloc[:, 1:].mean(numeric_only=True)
    df.loc[len(df)] = ["Average", *avg.values]
    df.iloc[:, 1:] = (df.iloc[:, 1:].astype(float) * 100).round(2)
    return df


def summary_metrics(y_true, y_pred, probs, n_classes):
    out = dict(overall_accuracy=float((y_true == y_pred).mean() * 100))
    try:
        out["macro_roc_auc_prob"] = float(roc_auc_score(
            y_true, probs, multi_class="ovr", average="macro", labels=list(range(n_classes))) * 100)
    except ValueError:
        out["macro_roc_auc_prob"] = float("nan")
    return out

def plot_confusion(y_true, y_pred, class_names, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    n = len(class_names)
    fig, ax = plt.subplots(figsize=(1.0 * n + 3, 1.0 * n + 2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n), class_names, rotation=45, ha="right")
    ax.set_yticks(range(n), class_names)
    thr = cm.max() / 2 if cm.max() else 0
    for i in range(n):
        for j in range(n):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > thr else "black", fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_pr_roc(y_true, probs, class_names, prefix, title):
    n = len(class_names)
    fig_pr, ax_pr = plt.subplots(figsize=(7, 6))
    fig_roc, ax_roc = plt.subplots(figsize=(7, 6))
    for c in range(n):
        t = (y_true == c).astype(int)
        if t.sum() == 0 or t.sum() == len(t):
            continue
        pr, rc, _ = precision_recall_curve(t, probs[:, c])
        ax_pr.plot(rc, pr, label=f"{class_names[c]} (AP area={auc(rc, pr):.3f})")
        fpr, tpr, _ = roc_curve(t, probs[:, c])
        ax_roc.plot(fpr, tpr, label=f"{class_names[c]} (AUC={auc(fpr, tpr):.3f})")
    ax_roc.plot([0, 1], [0, 1], "k--", lw=0.8)
    for ax, xl, yl, name, fig in [(ax_pr, "Recall", "Precision", "PR", fig_pr),
                                  (ax_roc, "False Positive Rate", "True Positive Rate", "ROC", fig_roc)]:
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(f"{title} - {name} curve")
        ax.legend(fontsize=8, loc="lower left" if name == "PR" else "lower right")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(f"{prefix}_{name.lower()}.png", dpi=300)
        plt.close(fig)

def efficiency_metrics(model, test_ds, batch_size, device):
    params = sum(p.numel() for p in model.parameters())
    size_mb = sum(p.numel() * p.element_size() for p in model.state_dict().values()) / 1e6
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    predict(model, test_ds, batch_size, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    inf_ms = (time.perf_counter() - t0) * 1000 / len(test_ds)
    out = dict(parameters_M=params / 1e6, model_size_MB=size_mb, inference_ms_per_sample=inf_ms)
    if device.type == "cuda":
        out["peak_gpu_memory_MB"] = torch.cuda.max_memory_allocated() / 1e6
    return out


def full_report(model, ds, class_names, phase, out_dir, tag, batch_size, device):
    """Metrics table + plots for one phase (training / testing)."""
    y_true, y_pred, probs = predict(model, ds, batch_size, device)
    table = per_class_metrics(y_true, y_pred, class_names)
    table.to_csv(out_dir / f"metrics_{phase}.csv", index=False)
    plot_confusion(y_true, y_pred, class_names, f"{tag} - {phase} confusion matrix",
                   out_dir / f"confusion_{phase}.png")
    plot_pr_roc(y_true, probs, class_names, out_dir / f"{phase}", f"{tag} ({phase})")
    return table, summary_metrics(y_true, y_pred, probs, len(class_names))
