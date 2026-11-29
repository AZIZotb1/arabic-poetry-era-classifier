"""The two compared methods.

Method 1 (traditional): TF-IDF word + character n-grams -> logistic regression.
Method 2 (pretrained):  CAMeLBERT-CA (BERT pretrained on Classical Arabic),
                        fine-tuned with a classification head.
Both output P(Modern); the decision threshold is chosen on the dev set.
"""
import itertools
import json
import os
import random
import shutil
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

from .data_prep import LABELS
from .progress import LiveProgress, grid_progress

BERT_NAME = "CAMeL-Lab/bert-base-arabic-camelbert-ca"


def to_y(labels) -> np.ndarray:
    """'Classical'/'Modern' -> 0/1."""
    return (pd.Series(labels).values == "Modern").astype(int)


def best_threshold(y_true, p_modern, grid=np.arange(0.20, 0.81, 0.01)):
    """Decision threshold on P(Modern) that maximises macro F1 (use on dev only)."""
    scores = [(f1_score(y_true, (p_modern >= t).astype(int), average="macro"), t) for t in grid]
    f1, t = max(scores)
    return float(round(t, 2)), float(f1)


def set_seed(seed: int = 42):
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Method 1: TF-IDF + logistic regression
# ---------------------------------------------------------------------------
TFIDF_GRID = {
    "word_ngram": [(1, 1), (1, 2)],
    "char_ngram": [(2, 4), (2, 5)],
    "C": [2.0, 8.0, 32.0],
}


def make_features(word_ngram, char_ngram, max_features=400_000):
    """Word n-grams (era vocabulary) + character n-grams inside words (morphology, spelling)."""
    return FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=word_ngram, min_df=2,
                                 sublinear_tf=True, max_features=max_features)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=char_ngram, min_df=3,
                                 sublinear_tf=True, max_features=max_features)),
    ])


def tune_tfidf(train, dev, grid=TFIDF_GRID, seed=42, text_col="text", class_weight=None,
               max_features=400_000):
    """Grid search on the dev set. Returns (best_pipeline, results_table).

    Features are built once per n-gram setting and reused for every C.
    """
    y_tr, y_dv = to_y(train.label), to_y(dev.label)
    feat_settings = list(itertools.product(grid["word_ngram"], grid["char_ngram"]))
    bar = grid_progress(len(feat_settings) * len(grid["C"]), "Method 1 grid search")
    rows, best = [], None
    for word_ng, char_ng in feat_settings:
        feats = make_features(word_ng, char_ng, max_features)
        bar.set_postfix_str(f"vectorising word={word_ng} char={char_ng}")
        X_tr = feats.fit_transform(train[text_col])
        X_dv = feats.transform(dev[text_col])
        for C in grid["C"]:
            t0 = time.time()
            clf = LogisticRegression(C=C, max_iter=3000, random_state=seed,
                                     class_weight=class_weight).fit(X_tr, y_tr)
            p = clf.predict_proba(X_dv)[:, 1]
            f1 = f1_score(y_dv, (p >= 0.5).astype(int), average="macro")
            acc = accuracy_score(y_dv, (p >= 0.5).astype(int))
            t_best, f1_t = best_threshold(y_dv, p)   # selection uses the dev-tuned threshold
            rows.append({"word_ngram": str(word_ng), "char_ngram": str(char_ng), "C": C,
                         "dev_accuracy": round(acc, 4), "dev_macro_f1": round(f1, 4),
                         "dev_macro_f1_tuned": round(f1_t, 4), "threshold": t_best,
                         "fit_seconds": round(time.time() - t0, 1)})
            bar.update(1)
            bar.write(f"  word={word_ng} char={char_ng} C={C:<5} -> dev macro F1 = {f1:.4f} "
                      f"(tuned threshold {t_best}: {f1_t:.4f})")
            if best is None or f1_t > best[0]:
                best = (f1_t, feats, clf, (word_ng, char_ng, C))
    bar.close()
    _, feats, clf, params = best
    for _, vec in feats.transformer_list:
        vec.stop_words_ = None   # list of pruned n-grams: large and not needed for prediction
    pipe = Pipeline([("features", feats), ("clf", clf)])
    pipe.best_params_ = {"word_ngram": params[0], "char_ngram": params[1], "C": params[2]}
    return pipe, pd.DataFrame(rows).sort_values("dev_macro_f1_tuned", ascending=False)


def tfidf_proba(pipe, texts) -> np.ndarray:
    return pipe.predict_proba(list(texts))[:, 1]


# ---------------------------------------------------------------------------
# Method 2: fine-tuned CAMeLBERT-CA
# ---------------------------------------------------------------------------
def get_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def bert_proba(model, tokenizer, texts, max_len=320, batch_size=128, device=None, desc=None):
    """P(Modern) for every text, in batches, without gradient computation."""
    import torch
    from tqdm.auto import tqdm
    device = device or next(model.parameters()).device
    model.eval()
    texts = list(texts)
    order = np.argsort([len(t) for t in texts])   # similar lengths per batch -> less padding
    texts = [texts[i] for i in order]
    out = []
    use_amp = str(device).startswith("cuda")
    it = range(0, len(texts), batch_size)
    if desc:
        it = tqdm(it, desc=desc, unit="batch", leave=False)
    with torch.no_grad():
        for i in it:
            enc = tokenizer(texts[i:i + batch_size], truncation=True, max_length=max_len,
                            padding=True, return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(**enc).logits.float()
            out.append(torch.softmax(logits, -1)[:, 1].cpu().numpy())
    if not out:
        return np.array([])
    p = np.empty(len(texts))
    p[order] = np.concatenate(out)
    return p


# ---------------------------------------------------------------------------
# Whole poems: BERT reads at most 512 word pieces (about 35 verses), so a longer
# poem is cut into the fewest equal-sized windows that fit, and the window
# probabilities are averaged. TF-IDF reads the whole poem directly.
# ---------------------------------------------------------------------------
MAX_TOKENS = 510   # 512 minus [CLS] and [SEP]


def _split_balanced(verses, lens, max_tokens=MAX_TOKENS):
    """Cut a list of verses into the fewest consecutive groups of <= max_tokens."""
    total = sum(lens)
    k = max(1, -(-total // max_tokens))
    while True:
        target = total / k
        groups, start = [[] for _ in range(k)], 0
        for v, n in zip(verses, lens):
            g = min(k - 1, int((start + n / 2) // target))
            groups[g].append((v, n))
            start += n
        groups = [g for g in groups if g]
        if all(sum(n for _, n in g) <= max_tokens for g in groups) or k >= len(verses):
            return [[v for v, _ in g] for g in groups]
        k += 1


def make_windows(poems: pd.DataFrame, tok, verses_col="verses", max_tokens=MAX_TOKENS) -> pd.DataFrame:
    """One row per BERT window: `poem_idx` (row position in `poems`), `text`, `n_verses`, `label`."""
    verses = [list(vs) for vs in poems[verses_col]]
    flat = [v for vs in verses for v in vs]
    lens = [len(x) for x in tok(flat, add_special_tokens=False)["input_ids"]] if flat else []
    labels = poems["label"].tolist() if "label" in poems else [None] * len(poems)
    rows, i = [], 0
    for pi, vs in enumerate(verses):
        for chunk in _split_balanced(vs, lens[i:i + len(vs)], max_tokens):
            rows.append({"poem_idx": pi, "text": " ".join(chunk), "n_verses": len(chunk),
                         "label": labels[pi]})
        i += len(vs)
    return pd.DataFrame(rows)


def poem_proba(p_windows, windows: pd.DataFrame, weighted=True) -> np.ndarray:
    """Average window P(Modern) per poem (weighted by verses per window)."""
    idx = windows["poem_idx"].to_numpy()
    w = windows["n_verses"].to_numpy(float) if weighted else np.ones(len(windows))
    n = idx.max() + 1
    return (np.bincount(idx, weights=np.asarray(p_windows) * w, minlength=n)
            / np.bincount(idx, weights=w, minlength=n))


def bert_poem_proba(model, tok, poems, verses_col="verses", weighted=True, desc=None, device=None):
    """P(Modern) per poem from BERT (windows of <= 512 word pieces)."""
    win = make_windows(poems, tok, verses_col)
    p = bert_proba(model, tok, win["text"], max_len=512, batch_size=64, device=device, desc=desc)
    return poem_proba(p, win, weighted)


def tune_ensemble(y_true, p_tfidf, p_bert, weights=np.round(np.arange(0, 1.0001, 0.05), 2)):
    """Weighted average w*BERT + (1-w)*TF-IDF; w and threshold chosen on dev.
    Returns (best_w, best_threshold, best_f1, table)."""
    rows = []
    for w in weights:
        t, f1 = best_threshold(y_true, w * p_bert + (1 - w) * p_tfidf)
        rows.append({"w_bert": float(w), "threshold": t, "dev_macro_f1": round(f1, 4)})
    table = pd.DataFrame(rows)
    best = table.sort_values(["dev_macro_f1", "w_bert"], ascending=[False, False]).iloc[0]
    return float(best.w_bert), float(best.threshold), float(best.dev_macro_f1), table


def train_bert(train, dev, out_dir, lr=2e-5, epochs=3, batch_size=32, max_len=320,
               evals_per_epoch=4, patience=4, warmup=0.06, weight_decay=0.01,
               seed=42, log_path=None, curve_path=None, show_window=True,
               model_name=BERT_NAME, grad_accum=1):
    """Fine-tune a BERT model; keep the checkpoint with the best dev macro F1.

    Shows a live progress bar and loss / dev-F1 chart. Stops early when dev
    F1 has not improved for `patience` evaluations. If `dev` has a `poem_idx`
    column (BERT windows of whole poems), dev F1 is measured per poem.
    `batch_size` is the effective batch; it is split into `grad_accum` parts.
    """
    import torch
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)

    set_seed(seed)
    device = get_device()
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2, id2label=dict(enumerate(LABELS)),
        label2id={l: i for i, l in enumerate(LABELS)}).to(device)

    texts = train.text.tolist()
    y = to_y(train.label)
    poem_level = "poem_idx" in dev
    y_dev = (to_y(dev.groupby("poem_idx")["label"].first().sort_index()) if poem_level
             else to_y(dev.label))
    steps_per_epoch = len(texts) // batch_size
    total = steps_per_epoch * epochs
    eval_every = max(1, steps_per_epoch // evals_per_epoch)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = get_linear_schedule_with_warmup(opt, int(warmup * total), total)
    use_amp = device == "cuda"

    title = f"Method 2: {model_name.split('/')[-1]} fine-tuning (lr={lr:g})"
    prog = LiveProgress(title, total, log_path=log_path, show_window=show_window)
    prog.message(f"device={device}  train={len(texts)}  steps/epoch={steps_per_epoch}  "
                 f"eval every {eval_every} steps")
    history = {"step": [], "loss": [], "eval_step": [], "dev_f1": [], "dev_acc": []}
    best_f1, bad_evals, step = -1.0, 0, 0
    rng = np.random.RandomState(seed)

    model.train()
    stop = False
    for epoch in range(epochs):
        order = rng.permutation(len(texts))
        for b in range(steps_per_epoch):
            idx = order[b * batch_size:(b + 1) * batch_size]
            opt.zero_grad()
            loss_value = 0.0
            for part in np.array_split(idx, grad_accum):
                enc = tok([texts[i] for i in part], truncation=True, max_length=max_len,
                          padding=True, return_tensors="pt").to(device)
                labels = torch.tensor(y[part], device=device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    loss = model(**enc, labels=labels).loss / grad_accum
                loss.backward()
                loss_value += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            step += 1
            history["step"].append(step); history["loss"].append(loss_value)
            prog.step(step, loss_value, lr=sched.get_last_lr()[0])

            if step % eval_every == 0 or step == total:
                p = bert_proba(model, tok, dev.text, max_len=max_len, batch_size=32, device=device)
                torch.cuda.empty_cache()   # release evaluation buffers before training resumes
                if poem_level:
                    p = poem_proba(p, dev)
                pred = (p >= 0.5).astype(int)
                f1 = f1_score(y_dev, pred, average="macro")
                acc = accuracy_score(y_dev, pred)
                history["eval_step"].append(step); history["dev_f1"].append(f1)
                history["dev_acc"].append(acc)
                prog.evaluation(step, acc, f1)
                if f1 > best_f1:
                    best_f1, bad_evals = f1, 0
                    model.save_pretrained(out_dir); tok.save_pretrained(out_dir)
                    prog.message(f"  new best dev macro F1 {f1:.4f} -> saved to {out_dir}")
                else:
                    bad_evals += 1
                    if bad_evals >= patience:
                        prog.message(f"  early stopping: no improvement for {patience} evaluations")
                        stop = True
                model.train()
            if stop:
                break
        if stop:
            break
    prog.close(save_path=curve_path)
    history.update(lr=lr, best_dev_f1=best_f1, epochs_run=round(step / steps_per_epoch, 2),
                   minutes=round((time.time() - prog.t0) / 60, 1))
    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump(history, f)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return history


def tune_bert(train, dev, final_dir, learning_rates=(2e-5, 3e-5), work_dir="models/_runs",
              log_path=None, results_dir="results", show_window=True, **kw):
    """Fine-tune once per learning rate and keep the run with the best dev F1."""
    runs = []
    for lr in learning_rates:
        run_dir = os.path.join(work_dir, f"lr_{lr:g}")
        curve = os.path.join(results_dir, f"training_curve_lr_{lr:g}.png")
        h = train_bert(train, dev, run_dir, lr=lr, log_path=log_path, curve_path=curve,
                       show_window=show_window, **kw)
        runs.append({"lr": lr, "best_dev_macro_f1": round(h["best_dev_f1"], 4),
                     "epochs_run": h["epochs_run"], "minutes": h["minutes"], "dir": run_dir})
    best = max(runs, key=lambda r: r["best_dev_macro_f1"])
    if os.path.exists(final_dir):
        shutil.rmtree(final_dir)
    shutil.copytree(best["dir"], final_dir)
    shutil.copy(os.path.join(results_dir, f"training_curve_lr_{best['lr']:g}.png"),
                os.path.join(results_dir, "training_curve.png"))
    return pd.DataFrame(runs), best
