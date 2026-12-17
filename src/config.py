"""All tunable settings in one place. Values come from .env when present."""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
INDEX_DIR = BASE_DIR / "index"

# --- Embeddings ---------------------------------------------------------
# multilingual-e5-small: 118M parameters, ~470 MB download, strong on Arabic
# and English retrieval, runs on CPU in a second or two per question.
EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")

# E5 models want a task prefix on both sides. Other models need it empty.
QUERY_PREFIX = os.getenv("QUERY_PREFIX", "query: ")
PASSAGE_PREFIX = os.getenv("PASSAGE_PREFIX", "passage: ")

# --- Chunking -----------------------------------------------------------
# 700 characters is roughly 100-140 Arabic words: one topic-sized block.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "700"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# --- Retrieval ----------------------------------------------------------
TOP_K = int(os.getenv("TOP_K", "4"))
# Below this cosine score the chunk is treated as unrelated. Tuned for e5:
# off-topic questions land around 0.72-0.80, real questions above 0.86.
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.81"))

# hybrid search: share of the dense (embedding) score, rest is keyword TF-IDF
SEARCH_MODE = os.getenv("SEARCH_MODE", "hybrid")     # hybrid | dense | sparse
DENSE_WEIGHT = float(os.getenv("DENSE_WEIGHT", "0.65"))
# at most this many chunks from the same file in one answer
MAX_PER_FILE = int(os.getenv("MAX_PER_FILE", "2"))

# --- Generation (OpenRouter) -------------------------------------------
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# --- Generation (local Ollama) ------------------------------------------
# LLM_BACKEND=ollama runs the answer model on your own machine: no API key,
# no internet. Requires Ollama running (https://ollama.com) and a model
# pulled, e.g. `ollama pull qwen2.5:3b`.
LLM_BACKEND = os.getenv("LLM_BACKEND", "openrouter").strip().lower()
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

# --- Answer language: "en" (default) or "ar" ---
ANSWER_LANG = os.getenv("ANSWER_LANG", "en")

# --- Voice (optional) ---------------------------------------------------
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
