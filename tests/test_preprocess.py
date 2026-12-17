"""Pre-processing: normalisation, tokenisation, stop-words, stemming."""

from src import preprocess


def test_normalisation_unifies_arabic_letters():
    assert preprocess.normalize("أَسْيُوط") == preprocess.normalize("اسيوط")
    assert "ة" not in preprocess.normalize("جامعة")
    assert preprocess.normalize("ENGLISH") == "english"


def test_diacritics_and_tatweel_removed():
    assert preprocess.normalize("مُحَمَّـــد") == "محمد"


def test_tokenizer_keeps_arabic_and_latin():
    tokens = preprocess.tokenize("الذكاء الاصطناعي AI413")
    assert "الذكاء" in tokens
    assert "ai413" in tokens


def test_stopwords_are_dropped():
    kept = preprocess.remove_stopwords(preprocess.tokenize("ما هي شروط القبول في الكلية"))
    assert "شروط" in kept and "القبول" in kept
    assert "في" not in kept


def test_analyse_returns_every_step():
    out = preprocess.analyze("How many credit hours do I need?")
    for key in ("normalized", "tokens", "after_stopwords", "lemmas", "engine"):
        assert key in out
    assert out["tokens_count"] >= out["after_stopwords_count"]


def test_lemmatiser_reduces_words():
    stems = preprocess.lemmatize(["الطلاب", "studies"])
    assert len(stems) == 2
    assert all(isinstance(s, str) and s for s in stems)
