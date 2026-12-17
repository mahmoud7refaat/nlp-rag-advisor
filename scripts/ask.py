"""Ask a list of questions and print what was retrieved and what was answered.

    python scripts/ask.py                 # all questions in eval_questions.json
    python scripts/ask.py "سؤالي هنا"      # one question
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config, rag  # noqa: E402

QUESTIONS_FILE = Path(__file__).resolve().parent / "eval_questions.json"


def run_one(item, show_chunks=True):
    q = item["q"] if isinstance(item, dict) else item
    expect = item.get("expect", []) if isinstance(item, dict) else []
    must = item.get("must_contain", "") if isinstance(item, dict) else ""

    res = rag.answer(q, k=config.TOP_K)
    files = [s["file"] for s in res["sources"]]
    joined = " ".join(s["heading"] + " " + s["text"] for s in res["sources"])

    file_hit = any(f in files for f in expect) if expect else None
    text_hit = must in joined if must else None

    print("=" * 100)
    print("Q:", q)
    print(f"  mode={res['mode']}  retrieve={res['timing']['retrieve_ms']}ms  "
          f"generate={res['timing']['generate_ms']}ms")
    if show_chunks:
        for i, s in enumerate(res["sources"], 1):
            print(f"  [{i}] {s['score']:.3f}  {s['file']} :: {s['heading']}")
            print("       " + s["snippet"].replace("\n", " ")[:150])
    print("  ANSWER:")
    for line in res["answer"].splitlines():
        print("   ", line)
    if res.get("error"):
        print("  NOTE:", res["error"])
    print(f"  retrieval-ok: file={file_hit} text={text_hit}")
    return {"q": q, "file_hit": file_hit, "text_hit": text_hit, "mode": res["mode"],
            "files": files, "sources": res["sources"]}


if __name__ == "__main__":
    if len(sys.argv) > 1:
        items = [{"q": " ".join(sys.argv[1:])}]
    else:
        items = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))

    results = [run_one(it) for it in items]
    if len(results) > 1:
        print("=" * 100)
        print("SUMMARY")
        for r in results:
            ok = (r["file_hit"] is not False) and (r["text_hit"] is not False)
            print(f"  {'PASS' if ok else 'MISS'}  file={r['file_hit']} text={r['text_hit']}  {r['q']}")
        passed = sum(1 for r in results if (r["file_hit"] is not False) and (r["text_hit"] is not False))
        print(f"  {passed}/{len(results)} passed")
