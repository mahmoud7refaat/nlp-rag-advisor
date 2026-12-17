"""The whole pipeline in one function: question -> chunks -> answer."""

import time

from . import config, generator, indexer, preprocess


def answer(question: str, k: int = None, history=None) -> dict:
    """Run pre-processing + retrieval + generation and return everything the UI needs."""
    k = k or config.TOP_K
    started = time.time()

    analysis = preprocess.analyze(question)

    hits = indexer.search(question, k=k)
    retrieve_ms = (time.time() - started) * 1000

    gen_started = time.time()
    text, mode, error = generator.generate(question, hits, history=history)
    generate_ms = (time.time() - gen_started) * 1000

    sources = [
        {
            "file": h["file"],
            "heading": h["heading"],
            "score": h["score"],
            "snippet": h["text"][:500],
            "chars": len(h["text"]),
            "text": h["text"],
            "dense": h["dense"],
            "sparse": h["sparse"],
        }
        for h in hits
    ]
    return {
        "question": question,
        "answer": text,
        "sources": sources,
        "mode": mode,
        "error": error,
        "analysis": analysis,
        "context_chars": sum(s["chars"] for s in sources),
        "timing": {"retrieve_ms": round(retrieve_ms), "generate_ms": round(generate_ms)},
    }
