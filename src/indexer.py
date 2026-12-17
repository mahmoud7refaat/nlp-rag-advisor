"""Turn chunks into vectors and search them.

Storage is deliberately boring: one .npy matrix of normalised embeddings,
one chunks.json, one meta.json. Cosine similarity on normalised vectors is
a plain dot product, so no FAISS is needed and the whole search is 3 lines.
"""

import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import config, preprocess
from .chunking import build_chunks

INDEX_DIR = config.INDEX_DIR
EMB_PATH = INDEX_DIR / "embeddings.npy"
CHUNKS_PATH = INDEX_DIR / "chunks.json"
META_PATH = INDEX_DIR / "meta.json"


@lru_cache(maxsize=1)
def get_model(name: str = config.EMBED_MODEL):
    """Load the sentence-transformers model once per process."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def embed_texts(texts, model_name: str = config.EMBED_MODEL):
    model = get_model(model_name)
    return model.encode(
        list(texts),
        batch_size=32,
        normalize_embeddings=True,   # makes cosine == dot product
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype("float32")


def build_index(force: bool = False) -> dict:
    """Chunk data/, embed every chunk, write index files. Returns metadata."""
    if not force and META_PATH.exists():
        return json.loads(META_PATH.read_text(encoding="utf-8"))

    started = time.time()
    chunks = build_chunks()
    if not chunks:
        raise RuntimeError("No chunks found. Is data/ empty?")

    # The heading is prepended before embedding so a short chunk still carries
    # its topic ("مصروفات كلية الحاسبات" etc). It is not stored in the text.
    embed_inputs = [
        config.PASSAGE_PREFIX + f"{c['title']} — {c['heading']}\n{c['text']}" for c in chunks
    ]
    matrix = embed_texts(embed_inputs)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMB_PATH, matrix)
    CHUNKS_PATH.write_text(json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")

    meta = {
        "model": config.EMBED_MODEL,
        "query_prefix": config.QUERY_PREFIX,
        "passage_prefix": config.PASSAGE_PREFIX,
        "chunk_size": config.CHUNK_SIZE,
        "chunk_overlap": config.CHUNK_OVERLAP,
        "chunks": len(chunks),
        "files": len({c["file"] for c in chunks}),
        "dim": int(matrix.shape[1]),
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seconds": round(time.time() - started, 1),
    }
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta


@lru_cache(maxsize=1)
def load_index():
    """Return (chunks, matrix, meta). Raises a friendly error if not built."""
    if not (EMB_PATH.exists() and CHUNKS_PATH.exists() and META_PATH.exists()):
        raise FileNotFoundError(
            "Index not found. Run:  python scripts/build_index.py"
        )
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    matrix = np.load(EMB_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    return chunks, matrix, meta


def _sparse_text(text: str, heading: str = "") -> str:
    """Pre-processed text used by the keyword (TF-IDF) side of the search."""
    tokens = preprocess.tokenize(f"{heading} {text}")
    return " ".join(preprocess.lemmatize(preprocess.remove_stopwords(tokens)))


@lru_cache(maxsize=1)
def _sparse_index():
    """TF-IDF matrix over all chunks, built once and kept in memory."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    chunks, _, _ = load_index()
    texts = [_sparse_text(c["text"], c["heading"]) for c in chunks]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    return vectorizer, vectorizer.fit_transform(texts)


def _rrf(rank_lists, weights, k_rrf: int = 60):
    """Reciprocal Rank Fusion over several ranked lists (rank, not score based).

    RRF score for a document = sum over lists of  weight / (k_rrf + rank).
    It needs no score normalisation, which matters because e5 cosine scores
    are all compressed into a narrow band (0.85-0.90) and min-max scaling
    would throw away real ordering information.
    """
    fused = {}
    for ranks, weight in zip(rank_lists, weights):
        for rank, idx in enumerate(ranks):
            fused[int(idx)] = fused.get(int(idx), 0.0) + weight / (k_rrf + rank + 1)
    return fused


def _heading_rank(query: str, chunks):
    """Chunks whose section title shares words with the question, best first.

    A third ranked list for RRF: it catches the case where the question names
    the topic ("الكليات", "مصروفات") but the section body is mostly a list.
    """
    q = set(preprocess.lemmatize(preprocess.remove_stopwords(preprocess.tokenize(query))))
    scored = []
    for i, c in enumerate(chunks):
        h = set(preprocess.lemmatize(preprocess.remove_stopwords(preprocess.tokenize(c["heading"]))))
        overlap = len(q & h)
        if overlap:
            scored.append((overlap, i))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [i for _, i in scored]


def search(query: str, k: int = config.TOP_K, min_score: float = None, mode: str = None):
    """Return the top-k chunks as [{...chunk, score, dense, sparse}].

    mode="dense"  -> cosine similarity of the embeddings only
    mode="sparse" -> TF-IDF cosine only
    mode=None     -> hybrid: the two rankings fused with RRF
    """
    chunks, matrix, meta = load_index()
    prefix = meta.get("query_prefix", config.QUERY_PREFIX)
    q = embed_texts([prefix + query], model_name=meta["model"])[0]
    dense = matrix @ q                       # both sides are unit vectors

    mode = mode or config.SEARCH_MODE
    if mode == "dense":
        fused = {int(i): float(dense[i]) for i in range(len(chunks))}
        sparse = np.zeros_like(dense)
    else:
        vectorizer, matrix_sparse = _sparse_index()
        sparse = (vectorizer.transform([_sparse_text(query)]) @ matrix_sparse.T).toarray()[0]
        if mode == "sparse":
            fused = {int(i): float(sparse[i]) for i in range(len(chunks))}
        else:
            top_n = min(30, len(chunks))
            w = config.DENSE_WEIGHT
            fused = _rrf(
                [np.argsort(-dense)[:top_n], np.argsort(-sparse)[:top_n], _heading_rank(query, chunks)[:top_n]],
                [w * 0.85, (1 - w) * 0.85, 0.15],
            )

    order = sorted(fused, key=lambda i: -fused[i])
    floor = config.MIN_SCORE if min_score is None else min_score

    # Diversity: at most MAX_PER_FILE chunks from one file, so the answer is
    # not built from four slices of the same document.
    hits, per_file = [], {}
    for i in order:
        if float(dense[i]) < floor:          # the floor always refers to the dense score
            continue
        name = chunks[int(i)]["file"]
        if per_file.get(name, 0) >= config.MAX_PER_FILE:
            continue
        per_file[name] = per_file.get(name, 0) + 1
        hits.append(_hit(chunks[int(i)], fused, dense, sparse, i))
        if len(hits) == k:
            break

    # Second pass without the cap, in case the cap left us short.
    if len(hits) < k:
        seen = {h["id"] for h in hits}
        for i in order:
            if float(dense[i]) < floor or chunks[int(i)]["id"] in seen:
                continue
            hits.append(_hit(chunks[int(i)], fused, dense, sparse, i))
            if len(hits) == k:
                break
    return hits


def _hit(chunk, fused, dense, sparse, i):
    return {
        **chunk,
        "score": round(float(fused[i]), 5),
        "dense": round(float(dense[i]), 4),
        "sparse": round(float(sparse[i]), 4),
    }
