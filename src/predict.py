"""Prediction on new text, used by the Try it cell (no retraining).

Input: a poem or an excerpt of any length, one verse per line.
TF-IDF reads the whole text. BERT reads at most 512 word pieces (about 35
verses), so a longer poem is cut into equal windows and their probabilities
are averaged, exactly as in training and evaluation. The ensemble combines
the two probabilities with the weight chosen on the dev set.
"""
import json

import joblib
import pandas as pd

from .arabic_text import NORMALIZERS, arabic_ratio, normalize
from .methods import bert_poem_proba, get_device, tfidf_proba

MIN_RELIABLE_VERSES = 5
MODEL_NAMES = ["TF-IDF + LR", "CAMeLBERT", "Ensemble"]


def split_verses(text: str):
    """One verse per line. A verse written as 'first half ... second half' or
    with a tab between halves stays one verse."""
    return [line.strip() for line in str(text).splitlines() if line.strip()]


class EraPredictor:
    """Loads both trained models once and predicts Classical / Modern."""

    def __init__(self, tfidf_path, bert_dir, thresholds_path):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tfidf = joblib.load(tfidf_path)
        self.device = get_device()
        self.tok = AutoTokenizer.from_pretrained(bert_dir)
        self.bert = AutoModelForSequenceClassification.from_pretrained(bert_dir).to(self.device)
        with open(thresholds_path) as f:
            self.cfg = json.load(f)

    def check_input(self, text):
        """Return an error message for unusable input, otherwise None."""
        if text is None or not str(text).strip():
            return ("Please enter some Arabic poetry: paste one verse per line "
                    "(a whole poem, or at least 5 verses from one poem).")
        if arabic_ratio(text) < 0.5:
            return "The input does not look like Arabic text. Please paste Arabic verses."
        if len(normalize(text).split()) < 3:
            return "The input is too short. Please paste at least one full verse."
        return None

    def probabilities(self, verses_list):
        """P(Modern) from each model for a list of poems (each a list of raw verses)."""
        cfg = self.cfg
        tf_norm, bert_norm = NORMALIZERS[cfg["tfidf_norm"]], NORMALIZERS[cfg["bert_norm"]]
        tf_text = [" ".join(tf_norm(v) for v in vs) for vs in verses_list]
        poems = pd.DataFrame({"verses": [[bert_norm(v) for v in vs] for vs in verses_list]})
        p_tfidf = tfidf_proba(self.tfidf, tf_text)
        p_bert = bert_poem_proba(self.bert, self.tok, poems, "verses",
                                 weighted=cfg["bert_weighted_average"], device=self.device)
        w = cfg["ensemble_w_bert"]
        return {"TF-IDF + LR": p_tfidf, "CAMeLBERT": p_bert,
                "Ensemble": w * p_bert + (1 - w) * p_tfidf}

    def predict(self, text) -> dict:
        problem = self.check_input(text)
        if problem:
            return {"error": problem}
        verses = split_verses(text)
        probs = self.probabilities([verses])
        keys = {"TF-IDF + LR": "tfidf", "CAMeLBERT": "bert", "Ensemble": "ensemble"}
        out = {"verses": len(verses)}
        for name in MODEL_NAMES:
            p = float(probs[name][0])
            label = "Modern" if p >= self.cfg[keys[name]] else "Classical"
            conf = p if label == "Modern" else 1 - p
            out[name] = {"label": label, "p_modern": round(p, 3), "confidence": round(conf, 3)}
        if len(verses) < MIN_RELIABLE_VERSES:
            out["note"] = (f"Only {len(verses)} verse(s) given. The models are most reliable "
                           f"with {MIN_RELIABLE_VERSES} or more verses (ideally the whole poem).")
        return out


def show(result: dict):
    """Readable printout of a prediction."""
    if "error" in result:
        print("⚠", result["error"]); return
    print(f"Verses read: {result['verses']}")
    for name in MODEL_NAMES:
        r = result[name]
        tag = "  <- selected model" if name == "Ensemble" else ""
        print(f"  {name:<12} -> {r['label']:<9} (confidence {r['confidence']:.0%}, "
              f"P(Modern) = {r['p_modern']:.3f}){tag}")
    if "note" in result:
        print("Note:", result["note"])
