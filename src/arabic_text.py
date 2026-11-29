"""Arabic text normalisation used by every part of the project.

The same `normalize()` is applied to training data and to new input in the
Try it cell, so the models always see text prepared the same way.
"""
import re

# Short vowels, shadda, sukun, tanween, dagger alef and Quranic marks.
_TASHKEEL = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
_TATWEEL = "ـ"
# Anything that is not an Arabic letter or whitespace (digits, Latin, punctuation).
_NON_ARABIC = re.compile(r"[^ء-غف-ي\s]")
_SPACES = re.compile(r"\s+")

_LETTER_MAP = str.maketrans({
    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",   # alef variants -> bare alef
    "ى": "ي",                                 # alef maqsura -> ya
    "ة": "ه",                                 # ta marbuta -> ha
    "ؤ": "و", "ئ": "ي",                       # hamza on carriers -> carrier
})


def normalize(text: str) -> str:
    """Return a cleaned, normalised version of an Arabic verse."""
    if not isinstance(text, str):
        return ""
    text = _TASHKEEL.sub("", text)
    text = text.replace(_TATWEEL, "")
    text = text.translate(_LETTER_MAP)
    text = _NON_ARABIC.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


_NON_ARABIC_LIGHT = re.compile(r"[^ء-ي\s]")


def normalize_light(text: str) -> str:
    """Lighter variant: remove diacritics, tatweel and non-Arabic characters,
    but keep the letter forms (hamza, alef variants, ta marbuta, alef maqsura).
    Compared with `normalize` on dev data to choose the model input."""
    if not isinstance(text, str):
        return ""
    text = _TASHKEEL.sub("", text)
    text = text.replace(_TATWEEL, "")
    text = _NON_ARABIC_LIGHT.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


NORMALIZERS = {"full": normalize, "light": normalize_light}


def arabic_ratio(text: str) -> float:
    """Share of non-space characters that are Arabic letters (0..1)."""
    if not isinstance(text, str):
        return 0.0
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    arabic = sum(1 for c in chars if "؀" <= c <= "ۿ")
    return arabic / len(chars)
