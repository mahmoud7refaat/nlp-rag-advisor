"""Classic NLP pre-processing, shown in the UI and used by the TF-IDF baseline.

The embedding model has its own sub-word tokenizer, so it reads the raw
text. This module exists for three reasons:
  1. it shows the pipeline the course teaches (normalise -> tokenize ->
     stop-words -> lemmatize) right inside the app;
  2. it feeds the TF-IDF retriever we compare against embeddings;
  3. it makes the Arabic normalisation explicit (alef/ya/ta-marbuta forms).
"""

import re
import unicodedata

AR_STOPWORDS = """
في من على إلى عن أن إن كان كانت هذا هذه ذلك تلك التي الذي الذين ما لا لم لن قد كل بعض غير بين
هو هي هم هن أنا أنت نحن كنت كانوا يكون تكون عند لدى منذ حتى إذا أو ثم بل لكن كما وقد
و ف ب ك ل ال وال بال كال فال لل به بها له لها لهم منه منها فيه فيها عليه عليها
أي أية كيف كم متى أين ماذا لماذا هل نعم غير سوف يتم تم أيضا كذلك حيث عندما بينما
هناك هنا الآن بعد قبل فوق تحت أمام خلف خلال حول دون بدون مع ضد نحو
""".split()

EN_STOPWORDS = """
a an the and or but if then than that this these those of in on at to for from by with
without into over under about as is are was were be been being do does did not no nor
it its they them their there here what which who whom whose when where why how
can could should would will shall may might must i you he she we us our your my me
also more most such only own same so too very just
""".split()

STOPWORDS = set(AR_STOPWORDS) | set(EN_STOPWORDS)

_DIACRITICS = re.compile(r"[\u064B-\u0652\u0670\u0640\u06D6-\u06ED]")
_TOKEN = re.compile(r"[A-Za-z0-9\u0600-\u06FF]+")

_AR_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال", "و", "ف", "ب", "ك", "ل")
_AR_SUFFIXES = ("ها", "هم", "هن", "كم", "كن", "نا", "ات", "ون", "ين", "ان", "ية", "ة", "ي", "ه", "ك")
_EN_SUFFIXES = ("ies", "ing", "ers", "est", "ed", "es", "s")


def normalize(text: str) -> str:
    """Unicode-normalise, drop diacritics/tatweel, unify Arabic letter forms."""
    text = unicodedata.normalize("NFKC", text or "")
    text = _DIACRITICS.sub("", text)
    text = (
        text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
        .replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي")
        .replace("ة", "ه")
    )
    return re.sub(r"\s+", " ", text.lower()).strip()


def tokenize(text: str):
    """Split into word tokens (Arabic letters + Latin letters + digits)."""
    return _TOKEN.findall(normalize(text))


def remove_stopwords(tokens):
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def lemmatize(tokens):
    """Light rule-based stemmer, with NLTK's ISRI stemmer when it is installed."""
    isri = _nltk_isri()
    out = []
    for tok in tokens:
        if re.search(r"[\u0600-\u06FF]", tok):
            out.append(isri.stem(tok) if isri else _ar_light_stem(tok))
        else:
            out.append(_en_light_stem(tok))
    return out


def _ar_light_stem(tok: str) -> str:
    for p in _AR_PREFIXES:
        if tok.startswith(p) and len(tok) - len(p) >= 3:
            tok = tok[len(p):]
            break
    for s in _AR_SUFFIXES:
        if tok.endswith(s) and len(tok) - len(s) >= 3:
            tok = tok[: -len(s)]
            break
    return tok


def _en_light_stem(tok: str) -> str:
    for s in _EN_SUFFIXES:
        if tok.endswith(s) and len(tok) - len(s) >= 3:
            return tok[: -len(s)]
    return tok


_NLTK = {"checked": False, "isri": None}


def _nltk_isri():
    if not _NLTK["checked"]:
        _NLTK["checked"] = True
        try:
            from nltk.stem.isri import ISRIStemmer

            _NLTK["isri"] = ISRIStemmer()
        except Exception:
            _NLTK["isri"] = None
    return _NLTK["isri"]


def nltk_available() -> bool:
    return _nltk_isri() is not None


def analyze(text: str) -> dict:
    """Run the whole pipeline and return every intermediate step."""
    tokens = tokenize(text)
    kept = remove_stopwords(tokens)
    return {
        "normalized": normalize(text),
        "tokens": tokens,
        "tokens_count": len(tokens),
        "after_stopwords": kept,
        "after_stopwords_count": len(kept),
        "lemmas": lemmatize(kept),
        "stopwords_removed": len(tokens) - len(kept),
        "engine": "NLTK ISRI + built-in stop-word lists" if nltk_available() else "built-in rules",
    }
