"""Read the markdown knowledge base and cut it into overlapping chunks.

Chunking is section-first: the file is split on markdown headings, then each
section is packed into chunks of about CHUNK_SIZE characters with
CHUNK_OVERLAP characters of overlap. A chunk therefore never mixes two
topics, which keeps both retrieval and citations clean.
"""

import re
from pathlib import Path

from . import config


def load_documents(data_dir: Path = config.DATA_DIR):
    """Return [{file, title, text}] for every .md in data/ (SOURCES.md skipped)."""
    docs = []
    for path in sorted(Path(data_dir).glob("*.md")):
        if path.name.upper() == "SOURCES.MD":
            continue
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        docs.append({"file": path.name, "title": _first_heading(text) or path.stem, "text": text})
    return docs


def _first_heading(text: str) -> str:
    m = re.search(r"^#\s+(.+)$", text, flags=re.MULTILINE)
    return m.group(1).strip() if m else ""


def split_sections(text: str):
    """[(heading, body)] — one entry per markdown section."""
    sections, heading, body = [], "", []
    for line in text.splitlines():
        m = re.match(r"^(#{1,6})\s+(.+)$", line)
        if m:
            sections.append((heading, "\n".join(body).strip()))
            heading, body = m.group(2).strip(), []
        else:
            body.append(line)
    sections.append((heading, "\n".join(body).strip()))

    # A section that is only the "> source" note belongs with the next one.
    if len(sections) > 1:
        first = sections[0][1]
        if first and all(not ln.strip() or ln.startswith(">") for ln in first.splitlines()):
            sections[1] = (sections[1][0], (first + "\n\n" + sections[1][1]).strip())
            sections = sections[1:]

    return [(h, b) for h, b in sections if b.strip()]


def _pieces(paragraph: str, size: int):
    """Split an over-long paragraph on sentence ends, then hard-split."""
    if len(paragraph) <= size:
        return [paragraph]
    out = []
    for sent in re.split(r"(?<=[\.\!\?؟\u06D4])\s+|\n+", paragraph):
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) <= size:
            out.append(sent)
        else:
            out.extend(sent[i : i + size] for i in range(0, len(sent), size))
    return out


def chunk_section(body: str, size: int, overlap: int):
    """Pack one section's paragraphs into overlapping chunks."""
    chunks, buf = [], ""
    for block in re.split(r"\n\s*\n", body):
        block = block.strip()
        if not block:
            continue
        for piece in _pieces(block, size):
            if buf and len(buf) + len(piece) + 2 > size:
                chunks.append(buf)
                buf = _tail(buf, overlap)
            buf = (buf + "\n\n" + piece).strip() if buf else piece
    if buf.strip():
        chunks.append(buf)
    return [c.strip() for c in chunks if len(c.strip()) > 60]


def _tail(text: str, overlap: int) -> str:
    """Tail of the previous chunk (word-aligned) used as the overlap."""
    if overlap <= 0 or len(text) <= overlap:
        return ""
    tail = text[-overlap:]
    space = tail.find(" ")
    return tail[space + 1 :] if 0 <= space < 40 else tail


def build_chunks(data_dir: Path = config.DATA_DIR, size: int = None, overlap: int = None):
    """Return every chunk of the knowledge base with its metadata."""
    size = size or config.CHUNK_SIZE
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap

    out = []
    for doc in load_documents(data_dir):
        for heading, body in split_sections(doc["text"]):
            for i, chunk in enumerate(chunk_section(body, size, overlap)):
                out.append(
                    {
                        "id": f"{doc['file']}#{heading or '-'}#{i}",
                        "file": doc["file"],
                        "title": doc["title"],
                        "heading": heading or doc["title"],
                        "text": chunk,
                    }
                )
    return out
