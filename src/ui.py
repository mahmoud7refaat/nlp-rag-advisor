"""Streamlit interface: chat, source cards, pipeline trace, voice, feedback.

Bilingual: the toggle switches the interface labels and the answer language.
Everything the user sees is defined in LABELS so the two languages stay in
sync and no string is hard-coded inside the layout code.
"""

import re

import pandas as pd
import streamlit as st

from . import config, preprocess, rag, retrieve, voice

LABELS = {
    "en": {
        "title": "Ask me about studying at Assiut National University",
        "subtitle": (
            "Programs, admission, credit hours, grades and GPA, academic warnings, withdrawal, "
            "tuition and student services. Answers come only from the data files, with sources."
        ),
        "side_header": "🎓 Academic Advisor",
        "side_caption": "A RAG chatbot over the college's own documents",
        "chunks": "chunks from",
        "files": "files",
        "embeddings": "Embeddings",
        "chunk": "Chunk",
        "overlap": "overlap",
        "built": "Built",
        "settings": "⚙️ Retrieval settings",
        "topk": "Number of chunks (top-k)",
        "method": "Search method",
        "voice": "🎙️ Voice",
        "stt_on": "Speech-to-text is available (faster-whisper).",
        "stt_off": "Speech-to-text is not installed; the chat works on text. To enable: pip install -r requirements-voice.txt",
        "auto_speak": "Speak answers automatically",
        "engine": "Pre-processing engine",
        "model": "Model",
        "nokey": "no key (excerpt mode)",
        "reset": "🗑️ New conversation",
        "language": "Language / اللغة",
        "input": "Type your question…",
        "mic": "🎙️ Ask by voice (optional)",
        "spinner": "Searching the college files and preparing the answer…",
        "sources": "📚 Retrieved sources",
        "trace": "🔍 How this answer was produced",
        "pre": "1) Pre-processing",
        "ret": "2) Retrieval",
        "gen": "3) Generation",
        "tokens": "Tokens",
        "after": "After stop-words",
        "removed": "Removed",
        "retrieval_ms": "retrieval",
        "generation_ms": "generation",
        "confidence": "confidence",
        "feedback": "Was this answer useful?",
        "footer": (
            "⚠️ Not a replacement for student affairs: values marked with a warning sign must be "
            "confirmed against the official bylaw. Data lives in data/; after editing run: "
            "python scripts/build_index.py --force"
        ),
        "samples": [
            "How many credit hours do I need to graduate from the AI program?",
            "How much is the tuition for the Faculty of Computers?",
            "How is the cumulative GPA calculated?",
        ],
    },
    "ar": {
        "title": "اسألني عن الدراسة في جامعة أسيوط الأهلية",
        "subtitle": "البرامج، القبول، الساعات المعتمدة، التقديرات والمعدل، الإنذارات، الانسحاب، المصروفات وخدمات الطلاب. الإجابة من ملفات البيانات فقط، مع المصادر.",
        "side_header": "🎓 المرشد الأكاديمي",
        "side_caption": "شات بوت RAG على وثائق الكلية",
        "chunks": "قطعة من",
        "files": "ملف",
        "embeddings": "المتجهات",
        "chunk": "القطعة",
        "overlap": "تداخل",
        "built": "آخر بناء",
        "settings": "⚙️ إعدادات الاسترجاع",
        "topk": "عدد القطع (top-k)",
        "method": "طريقة البحث",
        "voice": "🎙️ الصوت",
        "stt_on": "تحويل الكلام لنص متاح (faster-whisper).",
        "stt_off": "تحويل الكلام غير مثبت؛ الشات يعمل بالنص. للتشغيل: pip install -r requirements-voice.txt",
        "auto_speak": "نطق الرد تلقائيًا",
        "engine": "محرك المعالجة",
        "model": "الموديل",
        "nokey": "بدون مفتاح (وضع المقتطفات)",
        "reset": "🗑️ محادثة جديدة",
        "language": "اللغة / Language",
        "input": "اكتب سؤالك…",
        "mic": "🎙️ اسأل بالصوت (اختياري)",
        "spinner": "بدور في ملفات الكلية وأجهز الإجابة…",
        "sources": "📚 المصادر المسترجعة",
        "trace": "🔍 كيف وصلت الإجابة",
        "pre": "1) المعالجة المسبقة",
        "ret": "2) الاسترجاع",
        "gen": "3) التوليد",
        "tokens": "التوكنز",
        "after": "بعد حذف stop-words",
        "removed": "محذوف",
        "retrieval_ms": "استرجاع",
        "generation_ms": "توليد",
        "confidence": "الثقة",
        "feedback": "هل الإجابة مفيدة؟",
        "footer": "⚠️ ليس بديلًا عن شؤون الطلاب: أي قيمة عليها علامة تحقق لازم تتأكد من اللائحة الرسمية. البيانات في data/، وبعد التعديل: python scripts/build_index.py --force",
        "samples": [
            "كام ساعة معتمدة محتاج عشان أتخرج من برنامج الذكاء الاصطناعي؟",
            "إيه مصروفات كلية الحاسبات والذكاء الاصطناعي؟",
            "إزاي بيتحسب المعدل التراكمي؟",
        ],
    },
}

CONF_BADGE = {
    "high": ("high confidence", "عالية"),
    "medium": ("medium confidence", "متوسطة"),
    "low": ("low confidence", "منخفضة"),
    "none": ("no match", "لا يوجد تطابق"),
}


def _ask(question: str, L):
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    result = rag.answer(question, k=st.session_state.top_k, history=history)
    result["confidence"] = retrieve.confidence(
        [{"dense": s["dense"]} for s in result["sources"]]
    )
    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append({"role": "assistant", "content": result["answer"], "result": result})
    st.session_state.last = result


def _speak(text: str):
    clean = re.sub(r"^>.*$", "", text, flags=re.MULTILINE).strip()
    lang = "ar" if re.search(r"[\u0600-\u06FF]", clean) else "en"
    st.components.v1.html(voice.tts_html(clean, lang), height=62)


def _badges(result, L):
    conf = result.get("confidence", "none")
    label = CONF_BADGE[conf][1] if config.ANSWER_LANG == "ar" else CONF_BADGE[conf][0]
    st.markdown(
        f"<span class='badge'>{result['mode']}</span>"
        f"<span class='badge'>{L['confidence']}: {label}</span>"
        f"<span class='badge'>{L['retrieval_ms']} {result['timing']['retrieve_ms']} ms</span>"
        f"<span class='badge'>{L['generation_ms']} {result['timing']['generate_ms']} ms</span>",
        unsafe_allow_html=True,
    )


def _source_cards(result, L):
    if not result["sources"]:
        return
    with st.expander(f"{L['sources']} ({len(result['sources'])})", expanded=False):
        for i, s in enumerate(result["sources"], start=1):
            st.markdown(
                f"**[{i}] \u2066{s['file']}\u2069** — {s['heading']}  \n"
                f"<span class='badge'>dense {s['dense']:.2f}</span>"
                f"<span class='badge'>sparse {s['sparse']:.2f}</span>"
                f"<span class='badge'>{s['chars']} chars</span>",
                unsafe_allow_html=True,
            )
            st.caption(s["snippet"].replace("\n", " ")[:420] + " …")


def _trace(result, L):
    with st.expander(L["trace"], expanded=False):
        a = result["analysis"]
        t1, t2, t3 = st.tabs([L["pre"], L["ret"], L["gen"]])
        with t1:
            st.caption(f"{L['engine']}: {a['engine']}")
            st.code(a["normalized"], language=None)
            c1, c2, c3 = st.columns(3)
            c1.metric(L["tokens"], a["tokens_count"])
            c2.metric(L["after"], a["after_stopwords_count"])
            c3.metric(L["removed"], a["stopwords_removed"])
            st.caption(" · ".join(a["tokens"][:40]))
            st.caption(" · ".join(a["lemmas"][:40]))
        with t2:
            df = pd.DataFrame(
                [
                    {
                        "#": i,
                        "file": s["file"],
                        "section": s["heading"],
                        "dense": s["dense"],
                        "sparse": s["sparse"],
                        "fused": s["score"],
                    }
                    for i, s in enumerate(result["sources"], start=1)
                ]
            )
            if not df.empty:
                st.dataframe(df, hide_index=True, use_container_width=True)
                st.bar_chart(df.set_index("#")[["dense", "sparse"]], height=170)
        with t3:
            st.caption(
                f"mode={result['mode']} · model="
                f"{config.OPENROUTER_MODEL if config.OPENROUTER_API_KEY else 'none'} · "
                f"context={result['context_chars']} chars"
            )


def main():
    st.set_page_config(page_title="Academic Advisor | Assiut National University", page_icon="🎓", layout="wide")
    st.markdown(
        """
<style>
  html, body, [class*="css"] { font-family: "Segoe UI", Tahoma, "Noto Naskh Arabic", sans-serif; }
  .stMarkdown p, .stMarkdown li, [data-testid="stChatMessage"] p { unicode-bidi: plaintext; }
  .badge { display:inline-block; font-size:12px; padding:2px 8px; border-radius:10px;
           background:#eef2ff; color:#3b4cca; margin-inline-end:6px; margin-top:4px; }
</style>
""",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        lang = st.radio("Language / اللغة", ["en", "ar"], horizontal=True,
                        index=["en", "ar"].index(config.ANSWER_LANG))
        config.ANSWER_LANG = lang
        L = LABELS[lang]

        st.header(L["side_header"])
        st.caption(L["side_caption"])
        try:
            _, _, meta = __import__("src.index", fromlist=["load"]).load()
            st.success(f"{meta['chunks']} {L['chunks']} {meta['files']} {L['files']}")
            st.caption(f"{L['embeddings']}: {meta['model'].split('/')[-1]} ({meta['dim']}d)")
            st.caption(f"{L['chunk']} {meta['chunk_size']} / {L['overlap']} {meta['chunk_overlap']}")
            st.caption(f"{L['built']}: {meta['built_at']}")
        except Exception as exc:
            st.error(str(exc))
            if st.button("Build index"):
                from .index import build

                build(force=True)
                st.rerun()

        st.divider()
        st.subheader(L["settings"])
        st.session_state.top_k = st.slider(L["topk"], 1, 8, config.TOP_K)
        mode = st.radio(
            L["method"],
            ["hybrid", "dense", "sparse"],
            index=["hybrid", "dense", "sparse"].index(config.SEARCH_MODE),
            help="hybrid = embeddings + TF-IDF fused with RRF",
        )
        config.SEARCH_MODE = mode

        st.divider()
        st.subheader(L["voice"])
        st.caption(L["stt_on"] if voice.stt_available() else L["stt_off"])
        auto_speak = st.toggle(L["auto_speak"], value=False)
        st.caption(f"{L['engine']}: {preprocess.analyze('test')['engine']}")
        st.caption(
            f"{L['model']}: "
            + (config.OPENROUTER_MODEL if config.OPENROUTER_API_KEY else L["nokey"])
        )
        if st.button(L["reset"]):
            st.session_state.messages = []
            st.session_state.last = None
            st.rerun()

    st.title(L["title"])
    st.caption(L["subtitle"])

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last" not in st.session_state:
        st.session_state.last = None

    if not st.session_state.messages:
        cols = st.columns(3)
        for col, sample in zip(cols, L["samples"]):
            if col.button(sample, use_container_width=True):
                _ask(sample, L)
                st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar="🎓"):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "result" in msg:
                res = msg["result"]
                _badges(res, L)
                if auto_speak and res.get("answer"):
                    _speak(res["answer"])
                _source_cards(res, L)
                _trace(res, L)
                st.feedback("thumbs", key=f"fb-{id(res)}", disabled=False)

    question = None
    try:
        audio = st.audio_input(L["mic"])
    except Exception:
        audio = None
    if audio is not None:
        text, info = voice.transcribe(audio.getvalue())
        if text:
            st.info(text)
            question = text
        else:
            st.warning(info)

    question = st.chat_input(L["input"]) or question

    if not question and not st.session_state.messages:
        qp = st.query_params.get("q")
        if qp:
            question = qp

    if question:
        with st.chat_message("user", avatar="🎓"):
            st.markdown(question)
        with st.chat_message("assistant", avatar="🎓"):
            with st.spinner(L["spinner"]):
                _ask(question, L)
            result = st.session_state.last
            st.markdown(result["answer"])
            _badges(result, L)
            if result.get("error"):
                st.caption(result["error"])
            if auto_speak:
                _speak(result["answer"])
            _source_cards(result, L)
            _trace(result, L)

    st.divider()
    st.caption(L["footer"])
