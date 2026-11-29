"""Loading, labelling, cleaning, sampling and poet-based splitting of APCD."""
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from tqdm.auto import tqdm

from .arabic_text import normalize

# APCD era label (Arabic) -> English name
ERA_NAMES = {
    "قبل الإسلام": "Pre-Islamic",
    "المخضرمين": "Mukhadramun",
    "الإسلامي": "Islamic",
    "الأموي": "Umayyad",
    "العباسي": "Abbasid",
    "المغرب والأندلس": "Andalusian",
    "الفاطمي": "Fatimid",
    "الأيوبي": "Ayyubid",
    "المملوكي": "Mamluk",
    "العثماني": "Ottoman",
    "بين الدولتين": "Between Two Dynasties",
    "الحديث": "Modern",
}
CLASSICAL_ERAS = ["Pre-Islamic", "Umayyad", "Abbasid", "Andalusian"]
MODERN_ERAS = ["Modern"]
LABELS = ["Classical", "Modern"]          # index 0, 1
LABEL2ID = {name: i for i, name in enumerate(LABELS)}


def load_apcd(cache_path: str = "data/apcd.parquet") -> pd.DataFrame:
    """Load APCD from a local parquet cache, downloading it from the Hub once."""
    if os.path.exists(cache_path):
        return pd.read_parquet(cache_path)
    from datasets import load_dataset
    df = load_dataset("arbml/APCD", split="train").to_pandas()
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    df.to_parquet(cache_path, index=False)
    return df


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Add English era names, the 2-class label (None for excluded eras) and poem ids."""
    df = df.copy()
    df["era_en"] = df["era"].map(ERA_NAMES)
    df["label"] = np.where(df["era_en"].isin(CLASSICAL_ERAS), "Classical",
                           np.where(df["era_en"].isin(MODERN_ERAS), "Modern", None))
    # APCD has no poem id, but the verses of one poem are stored consecutively.
    # A new poem starts whenever poet, rhyme letter (qafiyah) or meter changes.
    key = df["poet"].astype(str) + "|" + df["qafiyah"].astype(str) + "|" + df["meter"].astype(str)
    df["poem_id"] = (key != key.shift()).cumsum()
    df["verse_pos"] = df.groupby("poem_id").cumcount()
    return df


def clean(df: pd.DataFrame, min_words: int = 3) -> pd.DataFrame:
    """Normalise verses, drop short ones, remove duplicates and conflicting labels."""
    tqdm.pandas(desc="Normalising verses")
    df = df.copy()
    df["text"] = df["bayt"].progress_apply(normalize)
    df = df[df["text"].str.split().str.len() >= min_words]
    df = df[df["poet"].notna() & (df["poet"].str.strip() != "")]

    # Same verse text under both labels -> ambiguous, drop every copy.
    n_labels = df.groupby("text")["label"].nunique()
    conflicting = n_labels[n_labels > 1].index
    df = df[~df["text"].isin(conflicting)]
    # Remaining exact duplicates -> keep the first copy only.
    df = df.drop_duplicates(subset="text", keep="first")
    return df.reset_index(drop=True)


def build_excerpts(df: pd.DataFrame, size: int = 10, min_size: int = 5) -> pd.DataFrame:
    """Cut every poem into consecutive, non-overlapping excerpts of `size` verses.

    A final shorter piece is kept if it has at least `min_size` verses, so
    short poems still contribute. Each row is one excerpt: `text` joins the
    normalised verses with spaces and `verses` keeps them as a list.
    """
    df = df.sort_values(["poem_id", "verse_pos"])
    rows = []
    for pid, g in tqdm(df.groupby("poem_id", sort=False), desc="Building excerpts"):
        verses, originals = g["text"].tolist(), g["bayt"].tolist()
        first = g.iloc[0]
        for start in range(0, len(verses), size):
            chunk = verses[start:start + size]
            if len(chunk) < min_size:
                continue
            rows.append({
                "text": " ".join(chunk),
                "verses": chunk,
                "original": "\n".join(originals[start:start + size]),
                "n_verses": len(chunk),
                "label": first["label"], "era_en": first["era_en"],
                "poet": first["poet"], "meter": first["meter"],
                "qafiyah": first["qafiyah"], "poem_id": pid,
            })
    return pd.DataFrame(rows)


def sample_balanced(df: pd.DataFrame, per_classical_era: int = 25_000,
                    max_per_poet: int = 1_500, seed: int = 42) -> pd.DataFrame:
    """Balanced 2-class sample (works on verses or on excerpts).

    Classical: up to `per_classical_era` rows from each classical era.
    Modern: as many rows as the whole Classical class.
    No poet contributes more than `max_per_poet` rows, so a few prolific
    poets cannot dominate a class.
    """
    def cap_poets(part):
        # shuffle, then keep at most `max_per_poet` rows per poet
        return part.sample(frac=1, random_state=seed).groupby("poet").head(max_per_poet)

    parts = []
    for era in CLASSICAL_ERAS:
        era_df = cap_poets(df[df["era_en"] == era])
        parts.append(era_df.sample(min(len(era_df), per_classical_era), random_state=seed))
    classical = pd.concat(parts)

    modern = cap_poets(df[df["label"] == "Modern"])
    modern = modern.sample(min(len(modern), len(classical)), random_state=seed)

    out = pd.concat([classical, modern]).sample(frac=1, random_state=seed)
    return out.reset_index(drop=True)


def poet_split(df: pd.DataFrame, seed: int = 42, n_folds: int = 20,
               train_folds: int = 14, dev_folds: int = 3):
    """Split 70/15/15 so that every poet appears in exactly one split.

    StratifiedGroupKFold makes 20 poet-disjoint folds with similar class
    balance; 14 folds -> train, 3 -> dev, 3 -> test.
    """
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.empty(len(df), dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(df, df["label"], groups=df["poet"])):
        fold[idx] = k
    split = np.where(fold < train_folds, "train",
                     np.where(fold < train_folds + dev_folds, "dev", "test"))
    df = df.assign(split=split)
    return (df[df.split == "train"].reset_index(drop=True),
            df[df.split == "dev"].reset_index(drop=True),
            df[df.split == "test"].reset_index(drop=True))


def _verse_set(part: pd.DataFrame) -> set:
    if "verses" in part:
        return {v for vs in part["verses"] for v in vs}
    return set(part["text"])


def check_no_leakage(train, dev, test):
    """Assert that no poet and no single verse is shared between splits."""
    sets = {"train": train, "dev": dev, "test": test}
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared_poets = set(sets[a].poet) & set(sets[b].poet)
            shared_text = _verse_set(sets[a]) & _verse_set(sets[b])
            assert not shared_poets, f"{len(shared_poets)} poets shared by {a} and {b}"
            assert not shared_text, f"{len(shared_text)} verses shared by {a} and {b}"
    return True


def late_era_sample(df: pd.DataFrame, per_era: int = 300, seed: int = 42) -> pd.DataFrame:
    """Rows from the excluded eras, used only for the 'hard border' analysis."""
    late = df[df["label"].isna()]
    return (late.sample(frac=1, random_state=seed).groupby("era_en").head(per_era)
            .reset_index(drop=True))


# ---------------------------------------------------------------------------
# One-call pipeline used by the notebook and the training script
# ---------------------------------------------------------------------------
SETTINGS = dict(excerpt_size=15, min_excerpt=7, per_classical_era=25_000,
                max_per_poet=600, seed=42)


def prepare_splits(out_dir: str = "data/splits", rebuild: bool = False,
                   settings: dict = SETTINGS):
    """Return (train, dev, test, late, summary).

    Loads the saved splits if they exist; otherwise rebuilds them from APCD
    with the fixed settings and seed, and saves them for reproducibility.
    """
    import json
    paths = {n: os.path.join(out_dir, f"{n}.parquet") for n in ["train", "dev", "test", "late_eras"]}
    summary_path = os.path.join(out_dir, "summary.json")
    if not rebuild and all(os.path.exists(p) for p in paths.values()):
        parts = [pd.read_parquet(paths[n]) for n in ["train", "dev", "test", "late_eras"]]
        with open(summary_path, encoding="utf-8") as f:
            summary = json.load(f)
        return (*parts, summary)

    s = settings
    raw = add_labels(load_apcd())
    df = clean(raw)
    ex = build_excerpts(df, size=s["excerpt_size"], min_size=s["min_excerpt"])
    data = sample_balanced(ex[ex["label"].notna()], s["per_classical_era"], s["max_per_poet"], s["seed"])
    train, dev, test = poet_split(data, seed=s["seed"])
    check_no_leakage(train, dev, test)
    used_poets = set(data["poet"])
    late = late_era_sample(ex[~ex["poet"].isin(used_poets)], seed=s["seed"])

    summary = {
        "settings": s,
        "raw_verses": int(len(raw)),
        "raw_verses_per_era": raw["era_en"].value_counts().to_dict(),
        "raw_poets_per_era": raw.groupby("era_en")["poet"].nunique().to_dict(),
        "verses_after_cleaning": int(len(df)),
        "poems": int(df["poem_id"].nunique()),
        "excerpts_per_era": ex["era_en"].value_counts().to_dict(),
        "sampled_per_era": data["era_en"].value_counts().to_dict(),
    }
    os.makedirs(out_dir, exist_ok=True)
    for name, part in zip(["train", "dev", "test", "late_eras"], [train, dev, test, late]):
        part.to_parquet(paths[name], index=False)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return train, dev, test, late, summary


# ---------------------------------------------------------------------------
# Poem-level data (final task: a whole poem, or an excerpt of any length)
# ---------------------------------------------------------------------------
POEM_SETTINGS = dict(min_verses=5, eval_max_per_poet=300, seed=42)


def build_poems(df: pd.DataFrame, min_verses: int = 5) -> pd.DataFrame:
    """One row per poem: all its cleaned verses, in order.

    `verses` uses the full normalisation, `verses_light` the light one;
    `text` / `text_light` join them with spaces.
    """
    from .arabic_text import normalize_light
    df = df.sort_values(["poem_id", "verse_pos"])
    df = df.assign(light=[normalize_light(b) for b in tqdm(df["bayt"], desc="Light normalisation")])
    g = df.groupby("poem_id", sort=False)
    poems = pd.DataFrame({
        "verses": g["text"].agg(list),
        "verses_light": g["light"].agg(list),
        "original": g["bayt"].agg(lambda s: "\n".join(s)),
        "label": g["label"].first(), "era_en": g["era_en"].first(),
        "poet": g["poet"].first(), "meter": g["meter"].first(),
        "qafiyah": g["qafiyah"].first(), "n_verses": g.size(),
    }).reset_index()
    poems = poems[poems["n_verses"] >= min_verses]
    poems["text"] = poems["verses"].str.join(" ")
    poems["text_light"] = poems["verses_light"].str.join(" ")
    return poems.reset_index(drop=True)


def balance_poems(poems: pd.DataFrame, max_per_poet=None, seed: int = 42) -> pd.DataFrame:
    """Keep every Classical poem (at most `max_per_poet` per poet) and sample the
    same number of Modern poems. `max_per_poet=None` means no cap."""
    cap = max_per_poet if max_per_poet else 10 ** 9
    return sample_balanced(poems, per_classical_era=10 ** 9, max_per_poet=cap, seed=seed)


# Training subsets compared on dev (dev and test are always the same balanced sets)
TRAIN_SUBSETS = {
    "balanced, <=300 poems per poet": lambda d: balance_poems(d, 300),
    "balanced, no poet cap": lambda d: balance_poems(d, None),
    "all poems (class-weighted)": lambda d: d,
}


def training_subset(train_all: pd.DataFrame, name: str) -> pd.DataFrame:
    return TRAIN_SUBSETS[name](train_all).reset_index(drop=True)


def prepare_poem_splits(out_dir: str = "data/splits_poems", excerpt_dir: str = "data/splits",
                        rebuild: bool = False, settings: dict = POEM_SETTINGS):
    """Return (train_all, dev, test, summary) at poem level.

    Every poet keeps the split it had in the excerpt-level splits, so the data
    stays poet-disjoint. Labelled poets that the excerpt sampling never used go
    to train (they are in no dev/test split). Dev and test are class-balanced
    with a per-poet cap; `train_all` keeps every training poem, and the training
    subset (balanced or not, capped or not) is chosen on dev.
    """
    import json
    names = ["train_all", "dev", "test"]
    paths = {n: os.path.join(out_dir, f"{n}.parquet") for n in names}
    summary_path = os.path.join(out_dir, "summary.json")
    if not rebuild and all(os.path.exists(p) for p in paths.values()):
        parts = [pd.read_parquet(paths[n]) for n in names]
        with open(summary_path, encoding="utf-8") as f:
            return (*parts, json.load(f))

    s = settings
    assign = {}
    for split in ["train", "dev", "test"]:
        for poet in pd.read_parquet(os.path.join(excerpt_dir, f"{split}.parquet"), columns=["poet"]).poet.unique():
            assign[poet] = split
    df = clean(add_labels(load_apcd()))
    df = df[df["label"].notna()]
    poems = build_poems(df, s["min_verses"])
    poems["split"] = poems["poet"].map(assign).fillna("train")

    train_all = poems[poems.split == "train"].sample(frac=1, random_state=s["seed"]).reset_index(drop=True)
    dev = balance_poems(poems[poems.split == "dev"], s["eval_max_per_poet"], s["seed"])
    test = balance_poems(poems[poems.split == "test"], s["eval_max_per_poet"], s["seed"])
    check_no_leakage(train_all, dev, test)

    count = lambda d: d["label"].value_counts().to_dict()
    summary = {
        "settings": s,
        "poems_per_split": {n: count(d) for n, d in zip(names, [train_all, dev, test])},
        "poets_per_split": {n: int(d["poet"].nunique()) for n, d in zip(names, [train_all, dev, test])},
        "eras_per_split": {n: d["era_en"].value_counts().to_dict() for n, d in zip(names, [train_all, dev, test])},
        "verses_per_poem": {n: {q: float(v) for q, v in d["n_verses"].quantile([.25, .5, .75, .9]).items()}
                            for n, d in zip(names, [train_all, dev, test])},
    }
    os.makedirs(out_dir, exist_ok=True)
    for n, d in zip(names, [train_all, dev, test]):
        d.to_parquet(paths[n], index=False)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return train_all, dev, test, summary
