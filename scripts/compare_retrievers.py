"""Dense vs sparse vs hybrid retrieval on the same questions.

This is the number to quote in the discussion when asked "why not TF-IDF?"
and "why a hybrid?".

    python scripts/compare_retrievers.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import indexer  # noqa: E402

QUESTIONS = Path(__file__).resolve().parent / "eval_questions.json"
K = 4
MODES = [("tf-idf", "sparse"), ("embeddings", "dense"), ("hybrid", "hybrid")]


def ok(item, hits):
    files = [h["file"] for h in hits]
    text = " ".join(h["heading"] + " " + h["text"] for h in hits)
    file_ok = any(e in files for e in item.get("expect", [])) if item.get("expect") else True
    text_ok = item["must_contain"] in text if item.get("must_contain") else True
    return bool(file_ok and text_ok)


def main():
    items = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    scores = {name: 0 for name, _ in MODES}

    header = f"{'question':<58}" + "".join(f"{n:>12}" for n, _ in MODES)
    print(header)
    print("-" * len(header))
    for item in items:
        row = f"{item['q'][:56]:<58}"
        for name, mode in MODES:
            passed = ok(item, indexer.search(item["q"], k=K, mode=mode))
            scores[name] += passed
            row += f"{'PASS' if passed else 'miss':>12}"
        print(row)

    print("-" * len(header))
    n = len(items)
    print(f"hit@{K}   " + "   ".join(f"{name}: {scores[name]}/{n}" for name, _ in MODES))


if __name__ == "__main__":
    main()
