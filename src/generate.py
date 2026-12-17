"""Generation facade: grounded answer text from retrieved chunks."""

from .generator import generate  # noqa: F401


def answer_text(question: str, hits, history=None):
    """Return (answer, mode, error) where mode is 'llm', 'extractive' or 'no-context'."""
    return generate(question, hits, history=history)
