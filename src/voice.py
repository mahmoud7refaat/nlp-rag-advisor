"""Optional voice layer.

Input : faster-whisper (optional, installed from requirements-voice.txt).
Output: the browser's own speech synthesis, so nothing to install and no
        extra API key. Both halves fail soft: the app keeps working on text.
"""

import json
import tempfile


def stt_available() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except Exception:
        return False


AR_PROMPT = (
    "سؤال عن الكلية والجامعة: الساعات المعتمدة، التقدير، الإنذار، الأقسام، "
    "المصروفات، شؤون الطلاب، اللائحة، الترم، القسم، المادة."
)


def transcribe(audio_bytes: bytes, language: str | None = None):
    """Return (text, info). text is None when speech-to-text is unavailable."""
    try:
        from faster_whisper import WhisperModel
    except Exception:
        return None, "speech-to-text package not installed (pip install -r requirements-voice.txt)"

    from . import config

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.write(audio_bytes)
    tmp.close()

    try:
        model = _model(_size())
        segments, info = model.transcribe(
            tmp.name,
            language=language or "ar",
            beam_size=5,
            vad_filter=True,
            condition_on_previous_text=False,
            initial_prompt=AR_PROMPT if (language or "ar") == "ar" else None,
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return (text or None), f"lang={info.language} p={info.language_probability:.2f}"
    except Exception as exc:
        return None, f"transcription failed: {exc}"


_MODELS = {}


def _size() -> str:
    """Model size comes from config (WHISPER_MODEL); no extra download here."""
    from . import config

    return (config.WHISPER_MODEL or "base").strip() or "base"


def _model(size: str):
    if size not in _MODELS:
        from faster_whisper import WhisperModel

        _MODELS[size] = WhisperModel(size, device="cpu", compute_type="int8")
    return _MODELS[size]


def tts_html(text: str, lang: str = "ar") -> str:
    """HTML+JS that speaks `text` in the browser (Web Speech API)."""
    payload = json.dumps(text[:1200], ensure_ascii=False)
    return f"""
<div style="font:13px system-ui;color:#666">
  <button id="play" style="cursor:pointer;border:1px solid #ccc;background:#fff;border-radius:8px;padding:4px 10px">
    🔊 اسمع الرد / Listen
  </button>
  <span id="st"></span>
</div>
<script>
const text = {payload};
const lang = {json.dumps(lang)};
function speak() {{
  if (!('speechSynthesis' in window)) {{
    document.getElementById('st').textContent = 'المتصفح لا يدعم النطق / browser has no speech synthesis';
    return;
  }}
  window.speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = lang === 'ar' ? 'ar-EG' : 'en-US';
  u.rate = 1.0;
  const voices = window.speechSynthesis.getVoices();
  const pick = voices.find(v => v.lang && v.lang.toLowerCase().startsWith(lang === 'ar' ? 'ar' : 'en'));
  if (pick) u.voice = pick;
  document.getElementById('st').textContent = '...';
  u.onend = () => document.getElementById('st').textContent = '';
  window.speechSynthesis.speak(u);
}}
document.getElementById('play').addEventListener('click', speak);
if (window.__autoSpeak) speak();
</script>
"""
