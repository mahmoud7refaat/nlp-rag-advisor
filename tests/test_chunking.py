"""Chunking behaviour: section boundaries, overlap, size bounds."""

from src import config
from src.chunking import build_chunks, chunk_section, split_sections


def test_sections_split_on_headings():
    text = "# Title\n\nintro text\n\n## First\n\nbody one\n\n## Second\n\nbody two"
    sections = split_sections(text)
    headings = [h for h, _ in sections]
    assert "First" in headings and "Second" in headings
    assert all(body.strip() for _, body in sections)


def test_chunks_do_not_mix_sections():
    chunks = build_chunks()
    assert chunks
    for c in chunks:
        assert "## " not in c["text"], f"chunk from {c['file']} leaked a heading"


def test_chunk_size_is_respected():
    body = "\n\n".join(f"Sentence number {i} about the credit hour system and its rules." for i in range(60))
    chunks = chunk_section(body, size=400, overlap=80)
    assert chunks
    assert all(len(c) <= 400 + 40 for c in chunks), [len(c) for c in chunks]


def test_overlap_carries_context_forward():
    body = "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(6))
    chunks = chunk_section(body, size=300, overlap=120)
    assert len(chunks) > 1
    tail = chunks[0][-40:]
    assert any(tail[:15] in c for c in chunks[1:]), "no overlap between consecutive chunks"


def test_every_data_file_produces_chunks():
    files = {c["file"] for c in build_chunks()}
    assert len(files) >= 15
    assert all(f.endswith(".md") for f in files)
