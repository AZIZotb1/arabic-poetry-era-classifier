"""Metrics, significance tests and plots used in the Results section."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binom
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score)

from .data_prep import LABELS


def scores(y_true, y_pred) -> dict:
    return {"accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, average="macro")}


def report(y_true, y_pred) -> pd.DataFrame:
    rep = classification_report(y_true, y_pred, target_names=LABELS, output_dict=True, digits=4)
    return pd.DataFrame(rep).T.round(4)


def bootstrap_ci(y_true, pred_a, pred_b, n_boot=2000, seed=42):
    """95% bootstrap intervals for macro F1 of A, of B, and of the difference B - A."""
    rng = np.random.RandomState(seed)
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    n = len(y_true)
    fa, fb, diff = [], [], []
    for _ in range(n_boot):
        i = rng.randint(0, n, n)
        a = f1_score(y_true[i], pred_a[i], average="macro")
        b = f1_score(y_true[i], pred_b[i], average="macro")
        fa.append(a); fb.append(b); diff.append(b - a)
    ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    return {"A": ci(fa), "B": ci(fb), "B_minus_A": ci(diff)}


def mcnemar(y_true, pred_a, pred_b) -> dict:
    """Exact McNemar test: do the two methods make different numbers of errors?"""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    only_a = int(np.sum(a_ok & ~b_ok))   # A right, B wrong
    only_b = int(np.sum(~a_ok & b_ok))   # B right, A wrong
    n = only_a + only_b
    p = 1.0 if n == 0 else float(min(1.0, 2 * binom.cdf(min(only_a, only_b), n, 0.5)))
    return {"only_A_correct": only_a, "only_B_correct": only_b, "p_value": p}


def plot_confusions(y_true, preds: dict, path=None):
    fig, axes = plt.subplots(1, len(preds), figsize=(4.6 * len(preds), 4))
    axes = np.atleast_1d(axes)
    for ax, (name, pred) in zip(axes, preds.items()):
        cm = confusion_matrix(y_true, pred)
        ax.imshow(cm, cmap="Blues")
        for (r, c), v in np.ndenumerate(cm):
            ax.text(c, r, f"{v}\n({v / cm[r].sum():.1%})", ha="center", va="center",
                    color="white" if v > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], LABELS); ax.set_yticks([0, 1], LABELS)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(name)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def accuracy_by(df: pd.DataFrame, pred_cols: dict, by: str) -> pd.DataFrame:
    """Share of correct predictions per group (e.g. per era)."""
    out = {}
    for name, col in pred_cols.items():
        out[name] = (df[col] == df["label"]).groupby(df[by]).mean()
    res = pd.DataFrame(out)
    res.insert(0, "n", df.groupby(by).size())
    return res.round(4)
