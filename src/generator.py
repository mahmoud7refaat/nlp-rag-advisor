"""Turn retrieved chunks into an answer.

Two modes:
  llm        - OpenRouter chat completion, grounded in the chunks.
  extractive - no API key: pick the most relevant sentences out of the
               chunks and stitch them. The app still answers, just less
               fluently, so a demo never dies on a missing key.
"""

import re

import requests

from . import config

SYSTEM_PROMPT = """You are the academic advisor chatbot of Assiut National University (جامعة أسيوط الأهلية).

Rules you must follow:
1. Answer ONLY from the numbered context below. Never use outside knowledge, never guess numbers, dates, fees or rules.
2. If the context does not contain the answer, say IN THE ANSWER LANGUAGE that the available data does not cover this question, and tell the student to check with the college's student affairs office. Do not invent an answer.
3. Answer in the requested language (see the line below the rules). Keep the official Arabic term in brackets when you name a rule or a course.
4. Cite the context blocks you used with their numbers, like [1] or [2][3], right after the sentence they support.
5. Be short and direct: 3-6 sentences. Use bullet points only when listing several items.
6. If a value in the context is marked with the warning sign (needs verification), say so in your answer.
7. Write EVERY sentence in the answer language named below, including refusals, caveats and apologies. If the answer language is Arabic, never reply in English. Do not copy English sentences out of these rules."""


def _context_block(hits):
    lines = []
    for i, h in enumerate(hits, start=1):
        lines.append(f"[{i}] File: {h['file']} | Section: {h['heading']}\n{h['text']}")
    return "\n\n".join(lines)


def _user_prompt(question: str, hits, lang: str = "en") -> str:
    lang = "Arabic (العربية)" if lang == "ar" else "English"
    return (
        f"Answer language: {lang}\n\nContext:\n{_context_block(hits)}\n\n"
        f"Question: {question}\n\nAnswer:"
    )


def generate(question: str, hits, history=None, lang: str = "en"):
    """Return (answer_text, mode, error_or_None).

    `lang` is the answer language chosen in the UI ("en" by default). It is
    passed in rather than read from a module global so two sessions running
    in the same server process can never change each other's language.
    """
    if not hits:
        if lang == "ar":
            text = ("البيانات المتاحة لا تغطي هذا السؤال. الأفضل تسأل شؤون الطلاب في الكلية مباشرة.")
        else:
            text = ("The available data does not cover this question. Please check with the "
                    "college's student affairs office.")
        return (text, "no-context", None)
    backend = getattr(config, "LLM_BACKEND", "openrouter")
    if backend == "ollama":
        try:
            return _ask_ollama(question, hits, history, lang), "llm", None
        except Exception as exc:  # ollama not running / model not pulled
            return _extractive(question, hits, lang), "extractive", f"Ollama call failed: {exc}"
    if config.OPENROUTER_API_KEY:
        try:
            return _ask_openrouter(question, hits, history, lang), "llm", None
        except Exception as exc:  # network / auth / quota
            return _extractive(question, hits, lang), "extractive", f"OpenRouter call failed: {exc}"
    return _extractive(question, hits, lang), "extractive", None


def _ask_openrouter(question: str, hits, history=None, lang: str = "en") -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in (history or [])[-4:]:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": _user_prompt(question, hits, lang)})

    resp = requests.post(
        config.OPENROUTER_URL,
        headers={
            "Authorization": f"Bearer {config.OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "X-Title": "Academic Advisor RAG",
        },
        json={
            "model": config.OPENROUTER_MODEL,
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 700,
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def _ask_ollama(question: str, hits, history=None, lang: str = "en") -> str:
    """Same prompt as OpenRouter, sent to a local Ollama server.

    Ollama returns one JSON object when stream=False, so the answer is read
    straight out of message.content. Nothing here needs a key or internet.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in (history or [])[-4:]:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": _user_prompt(question, hits, lang)})

    resp = requests.post(
        config.OLLAMA_URL,
        json={
            "model": config.OLLAMA_MODEL,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.2, "num_predict": 700},
        },
        timeout=180,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip()


_BAD_LINE = re.compile(r"^(>|#|-{3,}|\*{3,})")
_LIST_START = re.compile(r"^(>|#{1,6}\s|[-*+]\s|\d+[.)]\s|\|)")


def _unwrap(text: str) -> str:
    """Join hard-wrapped source lines back into one line per paragraph.

    The data files are wrapped at ~100 characters and every blockquote line
    starts with ">", so splitting on newlines alone returns half-sentences.
    This rebuilds each paragraph (and each note) first, and leaves headings,
    bullets and table rows alone.
    """
    out = []
    for line in text.splitlines():
        stripped = line.strip()
        prev = out[-1] if out else ""
        if prev.strip().startswith(">"):
            cont = re.sub(r"^>\s*", "", stripped)
            if cont and not re.match(r"^#{1,6}\s", cont):
                out[-1] = prev.rstrip() + " " + cont
                continue
        if (
            stripped
            and not _LIST_START.match(stripped)
            and prev
            and not _LIST_START.match(prev.strip())
            and not prev.rstrip().endswith((".", "!", "?", "؟", ":", ";", "—"))
        ):
            out[-1] = prev.rstrip() + " " + stripped
        else:
            out.append(line)
    return "\n".join(out)


def _extractive(question: str, hits, lang: str = "en") -> str:
    """Fallback: rank sentences inside the best chunks by word overlap.

    Rules that make the output readable: skip markdown headings, blockquotes
    and FAQ question lines, keep table rows (they often hold the answer), and
    give a bonus to sentences that contain a number when the question asks for
    one. A chunk whose section title matches the question is weighted up.
    """
    q_words = set(_words(question))
    wants_number = bool(re.search(r"how many|how much|when|what|which|كام|كم|متى|إيه|ايه", question, re.I))
    scored = []
    for rank, hit in enumerate(hits[:4]):
        head_words = set(_words(hit["heading"]))
        head_bonus = 0.45 * (len(q_words & head_words) / (len(q_words) or 1))
        for sent in re.split(r"(?<=[\.\!\?؟])\s+|\n+", _unwrap(hit["text"])):
            sent = sent.strip(" -*\t")
            if sent.startswith("|"):        # a table row is often the answer itself
                cells = [c.strip(" *") for c in sent.strip("|").split("|")]
                sent = " — ".join(c for c in cells if c)
            sent = re.sub(r"^>\s*", "", sent).replace("**", "").strip()
            # drop bare links so a useful sentence is not thrown away with its URL
            sent = re.sub(r"<?https?://[^\s,;)\]]+>?", "", sent).replace("()", "").strip()
            sent = re.sub(r"\s+([,.;:])", r"\1", sent)
            if len(sent) < 25 or _BAD_LINE.match(sent):
                continue
            # a chunk can start mid-sentence: unbalanced brackets are the tell
            if sent.count(")") > sent.count("(") or sent.count("]") > sent.count("["):
                continue
            if sent.rstrip().endswith(("?", "؟")):
                continue
            words = set(_words(sent))
            if not words:
                continue
            overlap = len(q_words & words) / (len(q_words) or 1)
            bonus = 0.0
            if re.search(r"\d", sent):
                bonus += 0.20 if wants_number else 0.08
            scored.append((overlap + head_bonus + bonus + 0.15 / (rank + 1), sent, hit))
    scored.sort(key=lambda x: -x[0])

    picked, seen, per_file = [], set(), {}
    for _, sent, hit in scored:
        key = sent[:60]
        if key in seen or per_file.get(hit["file"], 0) >= 2:
            continue
        seen.add(key)
        per_file[hit["file"]] = per_file.get(hit["file"], 0) + 1
        picked.append(f"- {sent} [{_ltr(hit['file'])}]")
        if len(picked) == 3:
            break
    if not picked:
        picked = [f"- {hits[0]['text'][:400]} [{_ltr(hits[0]['file'])}]"]

    if lang == "ar":
        header = (
            "> وضع بدون مفتاح OpenRouter: دي مقتطفات من المصادر مباشرة، مش صياغة موديل لغوي. "
            "حط OPENROUTER_API_KEY في .env عشان تجيب إجابة مصاغة.\n\n"
        )
    else:
        header = (
            "> No OpenRouter key: these are raw excerpts from the sources, not a generated "
            "answer. Add OPENROUTER_API_KEY to .env for a written answer.\n\n"
        )
    return header + "\n".join(picked)


def _ltr(text: str) -> str:
    """Wrap a Latin run in LTR isolates so RTL text does not reorder it."""
    return "\u2066" + text + "\u2069"


def _words(text: str):
    text = re.sub(r"[^\w\s\u0600-\u06FF]", " ", text.lower())
    return [w for w in text.split() if len(w) > 2]


def _is_arabic(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", text))
