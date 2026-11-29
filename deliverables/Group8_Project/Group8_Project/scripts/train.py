"""Train and tune both methods on WHOLE POEMS, using the dev set only.

Run from the project root:   python scripts/train.py
Shows progress bars in the console and a live loss / dev-F1 chart window.
The test set is never touched here; it is used once, in the notebook.

Steps
  1. Poem-level poet-disjoint splits (data/splits_poems/)
  2. Method 1, TF-IDF + LR:
       a) set-up comparison: training subset x text normalisation
       b) n-gram / C grid search on the best set-up
  3. Method 2, BERT fine-tuning on whole poems (<= 512 word pieces per window):
       runs over learning rate, normalisation and pretrained model
  4. Dev-set choices: decision thresholds, window averaging, ensemble weight

Outputs
  models/tfidf_lr.joblib, models/bert_poem_era/
  results/tfidf_setup.csv, tfidf_grid.csv, bert_runs.csv, ensemble_grid.csv,
  results/thresholds.json, results/training_curve*.png, results/train_log.jsonl
"""
import gc
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.abspath("."))
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import joblib
import pandas as pd

from src import data_prep as dp
from src import methods as m

LOG = "results/train_log.jsonl"
BERT_FINAL = "models/bert_poem_era"
os.makedirs("results", exist_ok=True); os.makedirs("models", exist_ok=True)
RESUME = "--resume" in sys.argv   # reuse finished stages (TF-IDF, completed BERT runs)
if not RESUME:
    open(LOG, "w").close()
SHOW = "--no-window" not in sys.argv


def log(text):
    print(text, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps({"type": "message", "text": text, "time": time.strftime("%H:%M:%S")}) + "\n")


def text_col(norm):
    return "text" if norm == "full" else "text_light"


def verses_col(norm):
    return "verses" if norm == "full" else "verses_light"


SUBSETS = dp.TRAIN_SUBSETS   # training subsets compared on dev

t0 = time.time()
log("STEP 1/4  Poem-level splits (same poet split as before)")
train_all, dev, test, summary = dp.prepare_poem_splits(rebuild="--rebuild" in sys.argv)
log(f"  train_all={len(train_all)} dev={len(dev)} test={len(test)} poems")
y_dev = m.to_y(dev.label)
m.set_seed(42)

# ---------------------------------------------------------------- Method 1
log("STEP 2/4  Method 1: TF-IDF + LR")
TFIDF_DONE = RESUME and all(os.path.exists(f) for f in
                            ["results/tfidf_setup.csv", "results/tfidf_grid.csv", "models/tfidf_lr.joblib"])


def tfidf_stage():
    """Set-up comparison and grid search; returns (subset, norm, params, dev probabilities)."""
    log("  2a) set-up comparison on dev (word 1-2, char 2-5, C=8)")
    fixed = {"word_ngram": [(1, 2)], "char_ngram": [(2, 5)], "C": [8.0]}
    rows = []
    for subset, pick in SUBSETS.items():
        tr = pick(train_all)
        cw = "balanced" if subset.startswith("all") else None
        for norm in ["full", "light"]:
            _, g = m.tune_tfidf(tr, dev, grid=fixed, text_col=text_col(norm), class_weight=cw)
            f1 = float(g.dev_macro_f1_tuned.iloc[0])
            rows.append({"train_subset": subset, "normalisation": norm, "train_poems": len(tr),
                         "dev_macro_f1": round(f1, 4)})
            log(f"     {subset:<32} norm={norm:<5} train={len(tr):>6} -> dev F1 {f1:.4f}")
    setup = pd.DataFrame(rows).sort_values("dev_macro_f1", ascending=False)
    setup.to_csv("results/tfidf_setup.csv", index=False)
    best_setup = setup.iloc[0]
    SUBSET, TF_NORM = best_setup.train_subset, best_setup.normalisation
    train = dp.training_subset(train_all, SUBSET)
    log(f"  chosen: {SUBSET}, normalisation={TF_NORM}")

    log("  2b) grid search on dev")
    grid = {"word_ngram": [(1, 2), (1, 3)], "char_ngram": [(2, 5), (2, 6)], "C": [8.0, 32.0, 128.0]}
    cw = "balanced" if SUBSET.startswith("all") else None
    pipe, g = m.tune_tfidf(train, dev, grid=grid, text_col=text_col(TF_NORM), class_weight=cw,
                           max_features=1_000_000)
    g.to_csv("results/tfidf_grid.csv", index=False)
    joblib.dump(pipe, "models/tfidf_lr.joblib", compress=3)
    p_dev_tfidf = m.tfidf_proba(pipe, dev[text_col(TF_NORM)])
    t_tfidf, f1_tfidf = m.best_threshold(y_dev, p_dev_tfidf)
    log(f"  best TF-IDF {pipe.best_params_}  dev F1@{t_tfidf}={f1_tfidf:.4f}")
    params = {k: str(v) for k, v in pipe.best_params_.items()}
    return SUBSET, TF_NORM, params, p_dev_tfidf, t_tfidf, f1_tfidf


if TFIDF_DONE:
    setup = pd.read_csv("results/tfidf_setup.csv")
    SUBSET, TF_NORM = setup.iloc[0].train_subset, setup.iloc[0].normalisation
    pipe = joblib.load("models/tfidf_lr.joblib")
    for _, vec in pipe.named_steps["features"].transformer_list:
        vec.stop_words_ = None   # drop the pruned-n-gram list (not needed, large)
    joblib.dump(pipe, "models/tfidf_lr.joblib", compress=3)
    g = pd.read_csv("results/tfidf_grid.csv")
    TFIDF_PARAMS = {"word_ngram": g.word_ngram.iloc[0], "char_ngram": g.char_ngram.iloc[0], "C": str(g.C.iloc[0])}
    p_dev_tfidf = m.tfidf_proba(pipe, dev[text_col(TF_NORM)])
    t_tfidf, f1_tfidf = m.best_threshold(y_dev, p_dev_tfidf)
    log(f"  resumed: {SUBSET}, norm={TF_NORM}, {TFIDF_PARAMS}, dev F1@{t_tfidf}={f1_tfidf:.4f}")
else:
    SUBSET, TF_NORM, TFIDF_PARAMS, p_dev_tfidf, t_tfidf, f1_tfidf = tfidf_stage()
pipe = None
gc.collect()   # free the TF-IDF model's memory before BERT training
train = dp.training_subset(train_all, SUBSET)


# ---------------------------------------------------------------- Method 2
log("STEP 3/4  Method 2: BERT fine-tuning on whole poems")
from transformers import AutoModelForSequenceClassification, AutoTokenizer

CA, MIX = m.BERT_NAME, "CAMeL-Lab/bert-base-arabic-camelbert-mix"
tok = AutoTokenizer.from_pretrained(CA)   # CA and mix share the same vocabulary
windows = {}


def get_windows(norm):
    if norm not in windows:
        windows[norm] = (m.make_windows(train, tok, verses_col(norm)),
                         m.make_windows(dev, tok, verses_col(norm)))
        log(f"  windows ({norm}): train={len(windows[norm][0])} dev={len(windows[norm][1])}")
    return windows[norm]


runs = []


def run(name, model_name, lr, norm):
    out = f"models/_runs/{name}"
    hist = os.path.join(out, "history.json")
    if RESUME and os.path.exists(hist):
        h = json.load(open(hist))
        runs.append({"run": name, "model": model_name.split("/")[-1], "lr": lr, "normalisation": norm,
                     "best_dev_macro_f1": round(h["best_dev_f1"], 4), "epochs_run": h["epochs_run"],
                     "minutes": h["minutes"], "dir": out})
        log(f"  run {name}: resumed, best dev F1 {h['best_dev_f1']:.4f}")
        return h["best_dev_f1"]
    tr_w, dv_w = get_windows(norm)
    log(f"  run {name}: {model_name.split('/')[-1]} lr={lr:g} norm={norm}")
    h = m.train_bert(tr_w, dv_w, out, lr=lr, epochs=4, batch_size=32, grad_accum=2, max_len=512,
                     model_name=model_name, log_path=LOG, show_window=SHOW,
                     curve_path=f"results/training_curve_{name}.png")
    runs.append({"run": name, "model": model_name.split("/")[-1], "lr": lr, "normalisation": norm,
                 "best_dev_macro_f1": round(h["best_dev_f1"], 4), "epochs_run": h["epochs_run"],
                 "minutes": h["minutes"], "dir": out})
    pd.DataFrame(runs).drop(columns="dir").to_csv("results/bert_runs.csv", index=False)
    log(f"  run {name}: best dev F1 {h['best_dev_f1']:.4f} ({h['minutes']} min)")
    return h["best_dev_f1"]


fa = run("A_ca_lr2e-5", CA, 2e-5, "full")
fb = run("B_ca_lr3e-5", CA, 3e-5, "full")
best_lr = 2e-5 if fa >= fb else 3e-5
fc = run("C_ca_light", CA, best_lr, "light")
best_norm = "light" if fc > max(fa, fb) else "full"
run("D_mix", MIX, best_lr, best_norm)

best = max(runs, key=lambda r: r["best_dev_macro_f1"])
if os.path.exists(BERT_FINAL):
    shutil.rmtree(BERT_FINAL)
shutil.copytree(best["dir"], BERT_FINAL)
shutil.copy(f"results/training_curve_{best['run']}.png", "results/training_curve.png")
BERT_NORM = best["normalisation"]
log(f"  chosen BERT run: {best['run']} (dev F1 {best['best_dev_macro_f1']})")

# ---------------------------------------------------------------- dev choices
log("STEP 4/4  Thresholds, window averaging and ensemble (dev only)")
bert = AutoModelForSequenceClassification.from_pretrained(BERT_FINAL).to(m.get_device())
btok = AutoTokenizer.from_pretrained(BERT_FINAL)
dv_w = m.make_windows(dev, btok, verses_col(BERT_NORM))
p_win = m.bert_proba(bert, btok, dv_w.text, max_len=512, batch_size=64)
agg = {}
for weighted in [True, False]:
    p = m.poem_proba(p_win, dv_w, weighted)
    agg[weighted] = (m.best_threshold(y_dev, p), p)
WEIGHTED = agg[True][0][1] >= agg[False][0][1]
(t_bert, f1_bert), p_dev_bert = agg[WEIGHTED]
log(f"  BERT window averaging weighted={WEIGHTED}: dev F1@{t_bert}={f1_bert:.4f}")

w, t_ens, f1_ens, ens_table = m.tune_ensemble(y_dev, p_dev_tfidf, p_dev_bert)
ens_table.to_csv("results/ensemble_grid.csv", index=False)
log(f"  ensemble w_bert={w} threshold={t_ens}: dev F1={f1_ens:.4f}")

with open("results/thresholds.json", "w") as f:
    json.dump({
        "tfidf": t_tfidf, "bert": t_bert, "ensemble": t_ens, "ensemble_w_bert": w,
        "tfidf_norm": TF_NORM, "bert_norm": BERT_NORM, "bert_weighted_average": bool(WEIGHTED),
        "train_subset": SUBSET,
        "tfidf_params": TFIDF_PARAMS,
        "bert_run": best["run"], "bert_model": best["model"], "bert_lr": best["lr"],
        "dev_macro_f1": {"tfidf": round(f1_tfidf, 4), "bert": round(f1_bert, 4),
                         "ensemble": round(f1_ens, 4)},
    }, f, indent=2)
log(f"ALL DONE in {(time.time() - t0) / 60:.1f} min. Close the chart window to exit.")

if SHOW:
    import matplotlib.pyplot as plt
    plt.ioff(); plt.show()
