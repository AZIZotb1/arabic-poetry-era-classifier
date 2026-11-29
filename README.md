# Classical or Modern? Dating Arabic Poems by Unseen Poets

ARTI 404: Natural Language Processing, Section 9MA1 (Dr. Mohammed Mosuily) · Group 8 · Course project Option 4 (student-proposed) · Imam Abdulrahman Bin Faisal University, 2026–2027.

The notebook reads an Arabic poem, whole or an excerpt of any length (one verse per line), and predicts whether it is **Classical** (Pre-Islamic, Umayyad, Abbasid, Andalusian) or **Modern**. It compares two methods on poets never seen during training:

| Method | Type |
|---|---|
| TF-IDF (word 1–2-grams + char n-grams) + logistic regression | traditional |
| Fine-tuned **CAMeLBERT-CA** (BERT pretrained on Classical Arabic); long poems are read in 512-token windows | pretrained language model |
| Ensemble: 0.55 · BERT + 0.45 · TF-IDF (weight chosen on the development set) | selected model |

Test results on 4,902 poems by 231 unseen poets (`results/metrics.json`):

| Method | Accuracy | Macro F1 |
|---|---|---|
| TF-IDF + LR | 0.8978 | 0.8978 |
| CAMeLBERT-CA | 0.8947 | 0.8947 |
| Ensemble | 0.9115 | 0.9114 |

## Run it

**Main file:** `Classical_vs_Modern_Arabic_Poetry.ipynb`. Open it and choose *Run all*.

### Google Colab
1. Open the notebook in Colab (File → Open notebook → GitHub → paste `https://github.com/AZIZotb1/arabic-poetry-era-classifier`).
2. Run all. The first cell clones this repo and installs `requirements.txt`. The trained models and the data splits download automatically from the Hugging Face Hub.
3. A GPU is optional. With the default `TRAIN_FROM_SCRATCH = False`, a CPU runtime takes about 5–10 minutes.

### Local Jupyter
```bash
git clone https://github.com/AZIZotb1/arabic-poetry-era-classifier.git && cd arabic-poetry-era-classifier
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu130   # NVIDIA GPU; plain `pip install torch` for CPU
jupyter lab Classical_vs_Modern_Arabic_Poetry.ipynb
```

### Settings (first code cell)
| Setting | Default | Meaning |
|---|---|---|
| `TRAIN_FROM_SCRATCH` | `False` | `True` re-runs all dev tuning and training (about 2–3 h on an RTX 4070 Ti) with a live progress bar and a live loss / F1 chart |
| `REBUILD_DATA` | `False` | `True` re-downloads APCD (233 MB) and rebuilds the splits with the same seed |
| `RUN_EXTRA_ANALYSES` | `True` | Random-split vs poet-split comparison |

Training can also run outside Jupyter: `python scripts/train.py` shows progress in the console and a live chart window.

## Data
- **APCD**, the Arabic Poem Comprehensive Dataset: https://huggingface.co/datasets/arbml/APCD (1,831,770 labelled verses).
- Preparation:
  - Remove diacritics and tatweel, and normalise letter variants.
  - Remove duplicates and verses with conflicting labels.
  - Rebuild whole poems from consecutive rows (poems with at least 5 verses).
  - Balance the dev and test classes; training keeps all poems with class weights.
  - Split 70/15/15 **by poet**. No poet and no verse appears in two splits.
- The prepared splits are hosted on the Hugging Face Hub at [aziz-dev0/classical-vs-modern-poems-splits](https://huggingface.co/datasets/aziz-dev0/classical-vs-modern-poems-splits); the notebook downloads them into `data/` automatically, so the results can be reproduced exactly.
- The trained models are at [aziz-dev0/camelbert-classical-vs-modern-poems](https://huggingface.co/aziz-dev0/camelbert-classical-vs-modern-poems) and are downloaded into `models/` the same way.

## Repository layout
```
Classical_vs_Modern_Arabic_Poetry.ipynb   main notebook
src/arabic_text.py     Arabic normalisation
src/data_prep.py       loading, labels, cleaning, poem rebuild, poet split
src/methods.py         Method 1, Method 2 and the ensemble (training, tuning, prediction)
src/progress.py        live progress bar + loss/F1 chart
src/evaluation.py      metrics, bootstrap CI, McNemar test, plots
src/predict.py         Try it predictor (input checks, no retraining)
scripts/train.py       train both methods from the command line
data/splits_poems/     train / dev / test poems (parquet)
data/splits/           first-version excerpt splits (raw statistics, late-era sample)
results/               metrics, predictions, figures
```

## Team
| Role | Name | Student ID |
|---|---|---|
| Team leader | Abdulaziz Mashal Alutaibi | 2230001218 |
| Member 2 | Abdulsamad Mohammed Alhassan | 2230002909 |
| Member 3 | Majed Mohammed Al Hajri | 2230003672 |

## Credits
- APCD: Yousef et al., 2019.
- CAMeLBERT-CA: Inoue et al., 2021.
- Libraries: scikit-learn, Hugging Face transformers and datasets, PyTorch.
- AI assistance: An AI assistant (Claude) helped search for the dataset and pretrained models, structure and debug the code, and format the documents. The team reviewed all code and checked every result.
