# Setup from zero — Windows

This guide assumes a fresh Windows 10/11 laptop with nothing installed. Follow it top to bottom;
each step says what you should see when it worked. Total time: about 20 minutes, most of it downloads.

---

## Step 1 — Install Python

1. Go to https://www.python.org/downloads/ and download **Python 3.12** (any 3.10–3.12 works).
2. Run the installer. **On the first screen, tick "Add python.exe to PATH"** before clicking Install.
   This one checkbox prevents the most common error later.
3. Check it worked. Press `Win + R`, type `cmd`, press Enter, and run:

   ```bat
   python --version
   ```

   You should see `Python 3.12.x`. If you see "python is not recognized", reinstall and tick the box.

## Step 2 — Install VS Code

1. Download from https://code.visualstudio.com/ and install with the default options.
2. Open VS Code, go to the Extensions panel (`Ctrl + Shift + X`), search **Python**, and install the
   Microsoft extension.
3. Unzip the project folder somewhere simple, for example `C:\Users\<you>\Documents\nlp-rag-advisor`.
4. In VS Code: **File → Open Folder** and pick that folder.

## Step 3 — Open a terminal in the project

In VS Code: **Terminal → New Terminal** (`Ctrl + ~`). The prompt should show the project path.
Every command below runs in this terminal.

## Step 4 — Create and activate a virtual environment

```bat
python -m venv .venv
.venv\Scripts\activate
```

The prompt now starts with `(.venv)`. That means the environment is active.

> **If you get "running scripts is disabled on this system"** (PowerShell execution policy):
> run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, answer `Y`, then activate again.
> In `cmd.exe` instead of PowerShell, the activate command is `.venv\Scripts\activate.bat`.

## Step 5 — Install the dependencies

```bat
pip install -r requirements.txt
```

This downloads about 1.2 GB (torch is most of it) and takes 3–15 minutes depending on your connection.
If torch fails or crawls, install it from the CPU-only index first and then the rest:

```bat
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Step 6 — Add your OpenRouter key

1. Create a free key at https://openrouter.ai/keys.
2. In the project folder, copy the template:

   ```bat
   copy .env.example .env
   ```

3. Open `.env` in VS Code and paste the key after `OPENROUTER_API_KEY=` (no quotes, no spaces).
4. `.env` is gitignored — never commit it, never paste the key into the code.

Without a key the app still runs: it answers with excerpts from the sources and says so. That is the
fallback, not the intended experience.

## Step 7 — Build the index

```bat
python scripts/build_index.py
```

The first run downloads the embedding model (~470 MB) and prints something like:

```
Index ready:
  model           intfloat/multilingual-e5-small
  chunks          167
  files           15
  dim             384
```

## Step 8 — Run the app

```bat
streamlit run app.py
```

Your browser opens on http://localhost:8501. Ask a question; open "Retrieved sources" and
"How this answer was produced" under the answer. Stop the app with `Ctrl + C` in the terminal.

## Step 9 — Voice (optional, the bonus marks)

```bat
pip install -r requirements-voice.txt
```

Restart the app. The mic under the chat records your question and `faster-whisper` transcribes it
(the `base` model, ~150 MB, downloaded on first use). Spoken answers use the browser's own speech
engine, so nothing else is needed. Allow microphone access when the browser asks.

## Step 10 — Check everything works

```bat
python -m pytest -q          :: expect 22 passed
python scripts/evaluate.py   :: expect eval/report.md and eval/results.png to be written
```

---

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `python` is not recognized | Python is not on PATH. Reinstall with "Add python.exe to PATH", or use `py -3.12` instead of `python`. |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | PowerShell policy. Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again. |
| `streamlit` is not recognized | The venv is not active. Run `.venv\Scripts\activate` first. |
| `pip` installs into the wrong place | Same cause: activate the venv before installing. `where python` should point inside `.venv`. |
| `Error: [Errno 10048] address already in use` | Port 8501 is taken. Run `streamlit run app.py --server.port 8502`, or close the other app. |
| App says "Index not found" | Run `python scripts/build_index.py`. |
| Answers start with "No OpenRouter key" | `.env` is missing, or is named `env`/`env.txt`, or the key line is empty. The file must be `.env` in the project root. |
| HTTP 401 from OpenRouter | The key is wrong or was revoked. Create a new one. |
| HTTP 402 / 429 | Out of credits, or rate-limited (free models are limited per minute). Wait or switch `OPENROUTER_MODEL`. |
| Model download stalls or you are offline | Copy the model folder from another machine into `%USERPROFILE%\.cache\huggingface\hub`, or set `HF_HOME` to a folder that already has it. The app needs the model once; afterwards it works offline except for the LLM call. |
| First answer takes 10–20 seconds | The model loads into RAM once per process. Later answers take about a second. |
| Mic button does nothing | Allow microphone access in the browser; make sure `requirements-voice.txt` is installed. |
| Arabic text looks reversed in the terminal | Cosmetic only: Windows terminals do not do bidi. The app itself renders correctly. |

## Where things live

- `data/` — the knowledge base. Edit a file, then run `python scripts/build_index.py --force`.
- `.env` — your key and optional tuning (model, top-k, chunk size, answer language).
- `index/` — generated; safe to delete and rebuild.
- `eval/report.md` — the numbers to quote in the discussion.
