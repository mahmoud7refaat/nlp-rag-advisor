# Discussion guide — NLP project: an academic-advisor RAG chatbot

> Read this once before the discussion, then once out loud. Every number here was measured on the
> build in this folder. The goal is to understand every line, not to memorise it.

## 1. The project in two lines

A chatbot that answers student questions about studying at Assiut National University — programs,
admission, credit hours, grades and GPA, warnings, withdrawal, tuition, services — using **only** the
documents in `data/`, showing the sources it used, and saying plainly when the data does not cover a
question.

The problem it solves: a general language model does not know this college's fee table or its bylaw.
Instead of training it from scratch, we hand it the right passage at question time. That is **RAG**.

## 2. Why RAG and not fine-tuning

| Criterion | RAG (what we built) | Fine-tuning |
|---|---|---|
| Data needed | plain documents, editable in seconds | thousands of labelled question/answer pairs |
| Updating a fact | edit a file, rebuild the index (~20 s) | retrain (hours, GPU, cost) |
| Hallucination | low: the model is bound to the context and cites it | still possible, with no source to check |
| Cost | no training, one small API call per question | GPU time plus a dataset |
| Traceability | every answer points at a file and a section | no direct source |
| Best for | changing data, answers that must be checkable | style, tone, a large fixed task |

The college's data changes every year (fees, programs, bylaws) and the examiner asks "where does this
number come from?". Both point to RAG. **We do not train any model**: the embedding model is
pretrained and the LLM only writes the answer from the retrieved context.

## 3. The pipeline

```
question
  -> (1) pre-processing: normalise -> tokenize -> drop stop-words -> stem   (visible in the UI)
  -> (2) embed the question with e5-small (384 numbers)
  -> (3) retrieve: cosine over 167 chunks + TF-IDF + title overlap -> RRF -> top 4
  -> (4) prompt: numbered chunks + strict grounding rules
  -> (5) LLM via OpenRouter (temperature 0.2) -> answer with [1][2] citations
  -> (6) UI: answer + source cards + confidence + pipeline trace
```

**(1) Pre-processing (`src/preprocess.py`).** Normalisation removes diacritics and tatweel, unifies
Arabic letter forms (alef variants, ya, ta-marbuta) and lowercases Latin text. Tokenisation splits
words. Stop-word removal drops words like the Arabic "fi / min / ala" from a built-in Arabic + English
list. Stemming reduces words to their root with NLTK's **ISRI stemmer**, with a light rule-based
fallback when NLTK is absent. Stemming cuts by rules and can produce a non-word; lemmatisation would
return a dictionary form, so we use the lighter stemming because it is faster and works well for search.

*An honest note the examiner may probe:* the embedding model does **not** consume this pre-processed
text — it has its own sub-word tokenizer. The pre-processing is shown in the UI for transparency and is
used by the TF-IDF side of the hybrid search and by the evaluation.

**(2) Embeddings (`src/indexer.py`).** `intfloat/multilingual-e5-small`: 118M parameters, **384
dimensions**, multilingual. Vectors are L2-normalised, so cosine similarity is a plain dot product. The
model expects the prefixes `passage:` (documents, at index time) and `query:` (questions); removing them
hurts retrieval. Why the small model: ~470 MB, runs on CPU in fractions of a second, good Arabic
support; the base/large variants add a little accuracy for 1.1 GB+ and slower answers, which 167 chunks
do not justify.

**(3) Retrieval (`src/retrieve.py`, `src/indexer.py`).** Three ranked lists: dense (cosine), sparse
(TF-IDF with 1-2 grams over the pre-processed text), and title overlap (chunks whose section heading
shares words with the question). They are fused with **Reciprocal Rank Fusion**:
`score = sum(w / (60 + rank))`, weights 0.55 / 0.30 / 0.15. RRF uses **ranks, not scores**, because e5
cosine scores are compressed into a narrow band (0.85-0.90) while TF-IDF spans 0-1; adding raw scores
lets one retriever dominate. A relevance floor of **0.81** on the dense score removes unrelated chunks,
and at most **two chunks per file** stop the answer being four slices of one document.

**(4) Prompt (`src/generator.py`).** Six rules: answer only from the context; say the data does not
cover the question when it does not; answer in the requested language, keeping the official Arabic term
in brackets; cite block numbers; stay to 3-6 sentences; repeat the warning sign on unverified values.

**(5) Generation.** OpenRouter chat completion, `temperature = 0.2` (stable, not creative),
`max_tokens = 700`. Without a key the app falls back to an **extractive** answer: sentences from the
retrieved chunks ranked by word overlap, table rows kept, headings and FAQ question lines dropped.

## 4. The numbers

| Metric | Value |
|---|---|
| Documents | 15 markdown files (12 topic files + 3 official bylaws) |
| Chunks | 167 |
| Chunk size / overlap | 700 / 150 characters |
| Vector dimensions | 384 |
| Index build time | ~20 s (once) |
| Retrieval latency | 20-50 ms |
| Generation latency | 1-3 s with an API key, ~0 ms extractive |
| **hit@1 / hit@4 / MRR (hybrid, 40 in-scope questions)** | **70% / 90% / 0.79** |
| TF-IDF only | 50% / 82% / 0.64 |
| Embeddings only | 68% / 90% / 0.78 |
| Refusal accuracy (6 out-of-scope questions) | 50% at the retrieval floor; the prompt is the second guard |

Reproduce them with `python scripts/evaluate.py`; the report is `eval/report.md` and the chart is
`eval/results.png`. Be straight about the limits: 40 questions is small, the corpus is small, and a
keyword method already scores well here — the gap opens on paraphrase and synonyms, which is why the
question set includes Arabic.

## 5. How to evaluate a system like this properly

**Retrieval:** `hit@k` (is the right chunk in the top k?), `MRR` (how high is the first correct one?),
built from 50-100 real student questions, each with a reference source.
**Answers:** *faithfulness* (is every sentence supported by the context?), *answer relevance*,
*citation accuracy*, and *refusal correctness* (does it say "not in the data" instead of inventing?).
Measured by human review or an LLM judge.
**Product:** latency, clarity of the sources, whether voice works on another machine.

## 6. Limitations to state before they are asked

1. **Bylaw provenance.** The three bylaws are issued by Assiut University's Faculty of Computers and
   Information (the government university), not by Assiut National University. Whether they apply
   verbatim needs confirmation from student affairs. The 144 credit hours figure matches the National
   University's own program page.
2. **Fees** are still press-sourced; the official announcement must replace `data/10-tuition-fees.md`.
3. **No reranker.** A cross-encoder over the top 20 would help; it costs a second model and latency.
4. **Short memory.** Only the last four turns go to the model.
5. **Dialect.** The multilingual model prefers formal Arabic; Egyptian dialect works but is less sharp.
6. **Security.** No auth, no rate limiting, and documents could contain text that tries to instruct the
   model (prompt injection). The prompt says the context is data, not instructions; a full fix needs
   filtering.
7. **Cost.** Every question is one API call; free models are rate-limited.

## 7. Fifteen questions you should expect

1. **What is RAG?** Retrieval-Augmented Generation: fetch relevant passages first, then let the model
   write the answer from them. It buys accuracy, sources and easy updates without training.
2. **Why not fine-tuning?** The data changes yearly, every answer needs a source, and we have no large
   labelled set. Training is expensive and freezes old facts into the weights.
3. **How do you chunk, and why 700 characters?** Split on headings first, then pack sections into
   ~700-character chunks with 150 characters of overlap. 700 characters is roughly 100-130 Arabic
   words: enough for one complete idea, small enough to stay focused. The overlap keeps a fact that
   sits on a boundary whole inside at least one chunk.
4. **Why split on headings first?** So a chunk never mixes two topics (fees + warnings), and so the
   citation can name a file and a section.
5. **How do you choose the chunks?** Cosine similarity, fused with TF-IDF and title overlap by RRF,
   then the top four above a 0.81 relevance floor.
6. **What is cosine similarity, and why not Euclidean distance?** Cosine measures the **angle** between
   vectors (direction = meaning) and ignores length; Euclidean distance is affected by magnitude. Text
   meaning lives in direction, so we use cosine and normalise the vectors to make it a dot product.
7. **Embeddings versus TF-IDF — which is better?** TF-IDF counts weighted words: no notion of meaning,
   so "tuition" and "fees" do not match. Embeddings place meaning in a vector space and catch synonyms
   and paraphrases. On our set: TF-IDF 82% hit@4, embeddings 90%, hybrid 90% with a better MRR. We use
   both because TF-IDF nails exact terms like "GPA" or "1,500".
8. **How do you stop hallucination?** Three layers: the prompt forbids outside knowledge and requires
   "not covered" when the context is silent; the answer must cite numbered blocks; the UI shows the
   same chunks so any unsupported sentence is visible. It is not zero — which is why evaluation matters.
9. **What if the question is outside the data?** The best chunk falls below the floor and the app says
   the data does not cover it. With a key, the prompt is a second guard.
10. **Where do transformers come in?** Both models are transformers. The embedding model is an encoder
    (BERT-like): we take the last hidden state, **mean-pool** it and normalise. The LLM is a decoder
    (GPT-like) that generates token by token with **causal attention**, and it tokenises with **BPE**.
11. **Why temperature 0.2?** Temperature reshapes the next-token distribution: high values add variety
    and risk, low values stick to the most likely token. We want stable, repeatable answers.
12. **Why such a small embedding model?** 167 chunks do not justify a large model. Bigger models add a
    little accuracy but cost download size and latency; a student needs this to run on a laptop. If the
    corpus grew to thousands of documents, the embedding model is the first thing to upgrade.
13. **How does it handle Arabic and English?** The model is multilingual, so an Arabic question can
    match an English passage. The prompt answers in the requested language, and the pre-processing
    handles diacritics and Arabic letter variants.
14. **How would you scale to 10,000 documents?** A real vector store (FAISS or pgvector) instead of a
    numpy matrix, batched indexing, a cross-encoder reranker over the top 20, hierarchical chunking
    (summary per document plus chunks), query rewriting for follow-ups, and continuous evaluation.
15. **What was the hardest part?** The data: no published study plan or bylaw at first, and fees only
    in press reports. The answer was to make provenance explicit — every claim carries a source, every
    unverified value carries a warning sign, and `data/SOURCES.md` lists exactly what must be replaced.

**If the examiner pushes further:** why not FAISS (167 x 384 is tiny; one dot product beats any index);
how to handle multi-part questions (decompose into sub-questions and retrieve for each); why 4 chunks
rather than 10 (each chunk adds prompt length, cost and distraction); does the overlap duplicate
content (a little, and the source cards deduplicate by file).

## 8. Three-minute demo script

Before you start: app running, key in `.env`, index built, and you have asked these questions once.

| Time | Do this | What it proves |
|---|---|---|
| 0:00-0:20 | Open the app: "an academic advisor that answers only from the college's documents, with sources" | the idea in one sentence |
| 0:20-0:50 | Ask **"How many credit hours do I need to graduate from the AI program?"**, then open the source cards | a precise answer (144) with a citation to the bylaw |
| 0:50-1:15 | Ask **"How much is the tuition for the Faculty of Computers?"** and point at the warning note | handling of unverified data |
| 1:15-1:40 | Ask **"What is the prerequisite for Deep Learning AI413?"**, then an out-of-scope question: **"What is the capital of France?"** | it reads the bylaw, and it refuses to invent |
| 1:40-2:15 | Open **"How this answer was produced"**: tokens, stop-words, stems, then the dense/sparse/fused table. Switch the search method to **sparse** and re-ask | you understand the pipeline, and TF-IDF alone is weaker |
| 2:15-2:35 | Toggle the interface to Arabic, ask in Arabic, use the mic, let it speak the answer | bilingual plus the voice bonus |
| 2:35-3:00 | Quote the numbers: 15 documents, 167 chunks, hit@4 90%, MRR 0.79, and the limits | you measured it and you know its edges |

**If the internet drops:** the extractive fallback answers from the sources without a key. Say it
plainly: "generation needs the network, retrieval does not".

## 9. Before the discussion

1. Know where each headline number lives: 144 credit hours (AI bylaw article 6/b), minimum load 9
   (article 9), warning below 2.00 cumulative (article 18), capstone after 70% of hours (article 12/e),
   field training 6 weeks after 50% (article 29).
2. Ask student affairs the one open question: are these bylaws the ones applied at the National
   University's college? Keep the answer; if unknown, say it is open.
3. Replace `data/10-tuition-fees.md` with the official fees announcement, then rebuild the index.
4. Re-run `python -m pytest -q` and `python scripts/evaluate.py` the day before, so the numbers you
   quote are the numbers the machine produces.
