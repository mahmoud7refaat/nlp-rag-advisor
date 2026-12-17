"""Out-of-scope questions must not retrieve anything the app would answer from."""

import pytest

from src import retrieve


@pytest.mark.parametrize(
    "question",
    [
        "What is the capital of France?",
        "Who won the 2026 World Cup?",
        "How do I cook koshari?",
    ],
)
def test_off_topic_question_retrieves_nothing(question):
    assert retrieve.retrieve(question, k=4) == []


def test_in_scope_question_still_retrieves():
    assert retrieve.retrieve("How much is the tuition for the Faculty of Computers?", k=4)
