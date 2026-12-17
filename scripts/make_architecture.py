"""Generate docs/architecture.png (no graphviz dependency, just PIL)."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 1500, 760
BG = "white"
BOX = (238, 242, 255)
EDGE = (59, 76, 202)
ACCENT = (255, 247, 237)
TEXT = (30, 30, 40)


def font(size):
    for name in ("DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def box(d, xy, title, lines, fill=BOX):
    d.rounded_rectangle(xy, radius=14, fill=fill, outline=EDGE, width=2)
    x0, y0, x1, y1 = xy
    d.text((x0 + 16, y0 + 12), title, fill=TEXT, font=font(21))
    for i, line in enumerate(lines):
        d.text((x0 + 16, y0 + 44 + i * 22), line, fill=(70, 70, 85), font=font(15))


def arrow(d, p1, p2):
    d.line([p1, p2], fill=EDGE, width=3)
    (x1, y1), (x2, y2) = p1, p2
    if abs(x2 - x1) > abs(y2 - y1):
        s = 1 if x2 > x1 else -1
        d.polygon([(x2, y2), (x2 - 10 * s, y2 - 6), (x2 - 10 * s, y2 + 6)], fill=EDGE)
    else:
        s = 1 if y2 > y1 else -1
        d.polygon([(x2, y2), (x2 - 6, y2 - 10 * s), (x2 + 6, y2 - 10 * s)], fill=EDGE)


img = Image.new("RGB", (W, H), BG)
d = ImageDraw.Draw(img)
d.text((40, 28), "Academic Advisor RAG — architecture", fill=TEXT, font=font(30))
d.text((40, 68), "15 markdown documents · 167 chunks · 384-dim embeddings · grounded answers with citations",
       fill=(90, 90, 100), font=font(17))

box(d, (40, 130, 300, 250), "1. Knowledge base", ["data/*.md — 15 files", "12 topic files + 3 bylaws", "every claim cited"])
box(d, (340, 130, 600, 250), "2. Chunking", ["section-first split", "700 chars / 150 overlap", "metadata: file + heading"])
box(d, (640, 130, 900, 250), "3. Embeddings", ["multilingual-e5-small", "384 dims, L2-normalised", "cosine = dot product"])
box(d, (940, 130, 1200, 250), "4. Index", ["index/embeddings.npy", "index/chunks.json", "index/meta.json"], fill=ACCENT)

box(d, (40, 320, 300, 470), "5. Pre-processing", ["normalise (Arabic forms)", "tokenize", "stop-words", "ISRI stemming"])
box(d, (340, 320, 600, 470), "6. Retrieve", ["dense: embeddings", "sparse: TF-IDF (1-2 grams)", "title-overlap ranking", "fuse with RRF + floor"])
box(d, (640, 320, 900, 470), "7. Prompt", ["top-4 chunks, numbered", "grounding rules", "cite [1][2]", "refuse if not covered"])
box(d, (940, 320, 1200, 470), "8. Generate", ["OpenRouter chat model", "temperature 0.2", "fallback: extractive"], fill=ACCENT)

box(d, (340, 550, 900, 690), "9. Streamlit UI (src/ui.py)",
    ["chat · EN/AR toggle · suggested questions",
     "source cards · confidence badge · pipeline trace",
     "mic input · spoken answers · thumbs feedback"])
box(d, (940, 550, 1200, 690), "Evaluation", ["eval/questions.json (46)", "hit@1 · hit@4 · MRR", "refusal accuracy", "scripts/evaluate.py"])

arrow(d, (300, 190), (340, 190))
arrow(d, (600, 190), (640, 190))
arrow(d, (900, 190), (940, 190))
arrow(d, (1070, 250), (1070, 300))
d.line([(1070, 300), (470, 300)], fill=EDGE, width=3)
arrow(d, (470, 300), (470, 320))
arrow(d, (300, 395), (340, 395))
arrow(d, (600, 395), (640, 395))
arrow(d, (900, 395), (940, 395))
arrow(d, (1070, 470), (1070, 550))
arrow(d, (900, 620), (940, 620))

d.text((40, 700), "Question → retrieve → ground → answer with sources. Every step is visible in the UI and measured by the harness.",
       fill=(90, 90, 100), font=font(16))

out = Path(__file__).resolve().parent.parent / "docs" / "architecture.png"
img.save(out)
print("wrote", out)
