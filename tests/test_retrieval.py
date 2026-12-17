"""Retrieval quality on a handful of questions, in English and Arabic."""

import json
from pathlib import Path

import pytest

from src import index, retrieve

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def ready():
    meta_path = ROOT / "index" / "meta.json"
    if not meta_path.exists():
        index.build()
    return True


CASES = [
    ("How many credit hours do I need to graduate from the AI program?",
     {"14-bylaw-artificial-intelligence.md", "06-graduation-requirements.md", "04-credit-hours-and-study-plan.md"}),
    ("How much is the tuition for the Faculty of Computers?",
     {"10-tuition-fees.md"}),
    ("When does a student get an academic warning?",
     {"07-academic-warning-and-dismissal.md", "14-bylaw-artificial-intelligence.md"}),
    ("كام ساعة معتمدة محتاج عشان أتخرج من برنامج الذكاء الاصطناعي؟",
     {"14-bylaw-artificial-intelligence.md", "06-graduation-requirements.md", "04-credit-hours-and-study-plan.md"}),
    ("إيه المتطلبات السابقة لمقرر التعلم العميق AI413؟",
     {"14-bylaw-artificial-intelligence.md"}),
]


@pytest.mark.parametrize("question,expected", CASES)
def test_expected_file_is_retrieved(ready, question, expected):
    hits = retrieve.retrieve(question, k=4)
    assert hits, f"nothing retrieved for {question}"
    assert any(h["file"] in expected for h in hits), [h["file"] for h in hits]


def test_confidence_labels(ready):
    assert retrieve.confidence([]) == "none"
    assert retrieve.confidence([{"dense": 0.95}]) == "high"
    assert retrieve.confidence([{"dense": 0.86}]) == "medium"
    assert retrieve.confidence([{"dense": 0.82}]) == "low"


def test_eval_questions_file_is_valid():
    items = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
    assert len(items) >= 40
    assert any(i["lang"] == "ar" for i in items)
    assert any(not i["in_scope"] for i in items)
