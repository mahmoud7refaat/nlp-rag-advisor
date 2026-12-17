# Academic Advisor — a grounded RAG chatbot for Assiut National University

[![tests](https://img.shields.io/badge/tests-22%20passed-brightgreen)](tests/)
[![eval](https://img.shields.io/badge/eval%20hit%404-90%25-blue)](eval/report.md)
[![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](requirements.txt)

A retrieval-augmented chatbot that answers student questions about studying at Assiut National
University — programs, admission, credit hours, grades and GPA, academic warnings, withdrawal,
tuition, student services — **only** from a curated knowledge base of 15 documents, with the
sources shown for every answer. It answers in English or Arabic, refuses questions the data does
not cover, and ships with an evaluation harness that produces its own numbers.

**Note:** the `data/` knowledge base is not included in this public repository. To run the project locally, add your own markdown documents under `data/` and rebuild the index with `python scripts/build_index.py --force`.

![architecture](docs/architecture.png)

## What it does

| | |
|---|---|
| **Grounded answers** | Every answer is built from the retrieved chunks only; the prompt forbids outside knowledge and forces citations like `[1][2]`. |
| **Bilingual** | English and Arabic in the data, the questions and the interface. A language toggle switches the UI and the answer language. |
| **Refuses when it should** | If the best chunk scores below the relevance floor, the app says the data does not cover the question instead of inventing an answer. |
| **Shows its work** | Under each answer: the retrieved source cards (file, section, scores, snippet) and a pipeline trace (tokens, stop-words, stems, dense/sparse/fused scores). |
| **Voice** | A mic button (browser recording → faster-whisper) and spoken answers (browser speech engine). Both degrade to text if unavailable. |
| **Measured** | 46 questions (40 in scope, English + Arabic, 6 deliberately out of scope) produce hit@1, hit@4, MRR and refusal accuracy for three retrievers. |

## Evaluation results

Produced by `python scripts/evaluate.py` on this exact index (167 chunks, 15 documents):

| Method | hit@1 | hit@4 | MRR | fact in context | refusal accuracy |
|---|---|---|---|---|---|
| TF-IDF only | 50% | 82% | 0.64 | 80% | 50% |
| Embeddings only | 68% | 90% | 0.78 | 82% | 50% |
| **Hybrid (shipped)** | **70%** | **90%** | **0.79** | **82%** | **50%** |

![evaluation](eval/results.png)

Full table, per-question detail and an honest reading of the numbers: [`eval/report.md`](eval/report.md).
Refusal is measured at the retrieval layer; with an API key the prompt is the second guard. The
trade-off is documented there: raising the relevance floor from 0.81 to 0.85 lifts refusal to 6/6
but drops hit@4 to 22/40, so 0.81 was kept.

## Quickstart (Windows, from zero)

Full step-by-step guide: **[SETUP.md](SETUP.md)**. The short version, in VS Code's terminal:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env          :: then paste your OpenRouter key into .env
python scripts/build_index.py
streamlit run app.py
```

Optional voice input and a spoken-answer engine:

```bat
pip install -r requirements-voice.txt
```

## Project structure

```
nlp-rag-advisor/
├── app.py                    entry point: streamlit run app.py
├── src/
│   ├── config.py             every setting, read from .env
│   ├── preprocess.py         normalise / tokenize / stop-words / ISRI stemming
│   ├── chunking.py           markdown -> sections -> overlapping chunks
│   ├── index.py              build and load the vector index (facade)
│   ├── indexer.py            embeddings, TF-IDF matrix, RRF search
│   ├── retrieve.py           retrieve() + confidence() (facade)
│   ├── generate.py           answer_text() (facade)
│   ├── generator.py          OpenRouter call, prompt, extractive fallback
│   ├── rag.py                the pipeline in one function
│   ├── ui.py                 the Streamlit interface (bilingual)
│   └── voice.py              speech-to-text (optional) + browser speech output
├── data/                     15 markdown documents: 12 topic files + 3 official bylaws
├── eval/                     questions.json, report.md, results.png
├── tests/                    pytest: chunking, pre-processing, retrieval, refusal
├── scripts/                  build_index.py, evaluate.py, ask.py, make_architecture.py
├── docs/                     architecture.png, discussion-guide-en.md
├── index/                    built artefacts (embeddings.npy, chunks.json, meta.json)
├── .github/workflows/ci.yml  installs, builds the index, runs pytest and the harness
└── requirements.txt          app deps · requirements-dev.txt: pytest · requirements-voice.txt
```

## Commands

```bat
streamlit run app.py                  :: the app
python scripts/build_index.py         :: build the index (add --force to rebuild)
python scripts/evaluate.py            :: full evaluation -> eval/report.md + eval/results.png
python scripts/ask.py                 :: ask the question set, print chunks and answers
python -m pytest -q                   :: 22 tests
python scripts/make_architecture.py   :: regenerate docs/architecture.png
```

## How it works

1. **Knowledge base** — 15 markdown files. Twelve cover the university, programs, admission, credit
   hours, grading, warnings, withdrawal, services and fees; three are the official program bylaws
   (Artificial Intelligence, Software Engineering, Computer Science) with article and page numbers.
2. **Chunking** — split on markdown headings first, then pack each section into ~700-character
   chunks with 150 characters of overlap, so a chunk never mixes two topics.
3. **Embeddings** — `intfloat/multilingual-e5-small` (384 dims, L2-normalised), cosine similarity
   computed as a dot product over a numpy matrix.
4. **Retrieval** — three ranked lists (dense, TF-IDF, section-title overlap) fused with Reciprocal
   Rank Fusion, a 0.81 relevance floor, and at most two chunks per file for source diversity.
5. **Prompt** — the top four chunks, numbered, with rules: answer only from context, cite the block,
   say so when the data does not cover the question, repeat the warning sign on unverified values.
6. **Generation** — OpenRouter chat completion at temperature 0.2. Without a key the app falls back
   to extractive answers built from the same chunks, so a demo never dies.

## Limitations

- **Bylaw provenance.** The three bylaws are issued by the Faculty of Computers and Information at
  Assiut University (the government university). Whether they apply verbatim at the National
  University's college needs confirmation from student affairs — flagged in the data and in
  `data/SOURCES.md`. The 144 credit hours figure matches the National University's own program page.
- **Fees** are still press-sourced; replace `data/10-tuition-fees.md` with the official announcement.
- **Small corpus.** 167 chunks is a course project, not a production service: no reranker, no query
  rewriting, no multi-hop, and only the last four turns of conversation are sent to the model.
- **Refusal** is a threshold, not a classifier; the prompt is the second guard.
- **No auth, no logging, no rate limiting.** Run it locally.

## Data and secrets

`data/` is plain markdown you can edit; rebuild the index after any change. `.env` is gitignored and
the key is read at runtime — nothing secret is committed. `.env.example` documents every setting.
