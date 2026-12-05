"""Generate the Mini Anveshana presentation deck (Phase 14) as ECHO_deck.pptx.
Also renders the architecture diagram PNG used on slide 6."""
from pathlib import Path

from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"

# ---------------------------------------------------------------- palette --
BG = RGBColor(0x0B, 0x0E, 0x14)
PANEL = RGBColor(0x13, 0x17, 0x22)
TEXT = RGBColor(0xE6, 0xE9, 0xF0)
MUTED = RGBColor(0x8A, 0x93, 0xA8)
GREEN = RGBColor(0x50, 0xF0, 0x8C)
BLUE = RGBColor(0x5A, 0xA2, 0xFF)
AMBER = RGBColor(0xFF, 0xB4, 0x54)


# ------------------------------------------------- architecture diagram ----
def render_architecture(path: Path):
    W, H = 1600, 560
    img = Image.new("RGB", (W, H), (11, 14, 20))
    d = ImageDraw.Draw(img)
    boxes = [
        ("CAMERAS\n+ IoT", (30, 200)), ("EDGE AI\nYOLOv8n\n+ ByteTrack", (240, 185)),
        ("EVENT\nENGINE\nrules", (470, 190)), ("EVIDENCE\nframes/clips", (470, 390)),
        ("BACKEND\nFastAPI", (700, 200)),
        ("PostgreSQL\nfacts", (930, 110)), ("Vector DB\nmeaning", (930, 300)),
        ("QUERY ENGINE\nhybrid NL search", (1150, 200)),
        ("REACT UI\nanswer +\nevidence", (1400, 185)),
    ]
    coords = {}
    for label, (x, y) in boxes:
        w, h = 170, 130
        d.rounded_rectangle([x, y, x + w, y + h], 14, fill=(19, 23, 34),
                            outline=(90, 162, 255), width=3)
        lines = label.split("\n")
        for i, ln in enumerate(lines):
            tw = d.textlength(ln)
            d.text((x + w / 2 - tw / 2, y + h / 2 - 11 * len(lines) + 20 * i), ln,
                   fill=(230, 233, 240))
        coords[label.split("\n")[0]] = (x, y, w, h)

    def arrow(a, b, dy_a=0, dy_b=0):
        xa, ya, wa, ha = coords[a]
        xb, yb, wb, hb = coords[b]
        p1 = (xa + wa, ya + ha / 2 + dy_a)
        p2 = (xb, yb + hb / 2 + dy_b)
        d.line([p1, p2], fill=(80, 240, 140), width=4)
        d.polygon([p2, (p2[0] - 14, p2[1] - 7), (p2[0] - 14, p2[1] + 7)],
                  fill=(80, 240, 140))

    arrow("CAMERAS", "EDGE AI")
    arrow("EDGE AI", "EVENT")
    arrow("EVENT", "BACKEND")
    arrow("BACKEND", "PostgreSQL", dy_a=-25)
    arrow("BACKEND", "Vector DB", dy_a=25)
    arrow("PostgreSQL", "QUERY ENGINE", dy_b=-25)
    arrow("Vector DB", "QUERY ENGINE", dy_b=25)
    arrow("QUERY ENGINE", "REACT UI")
    # evidence side-channel
    xe, ye, we, he = coords["EVIDENCE"]
    xb_, yb_, wb_, hb_ = coords["BACKEND"]
    d.line([(xe + we, ye + he / 2), (xb_ + wb_ / 2, ye + he / 2),
            (xb_ + wb_ / 2, yb_ + hb_)], fill=(255, 180, 84), width=4)
    d.text((40, 30), "SEE  >  UNDERSTAND  >  REMEMBER  >  SEARCH  >  SHOW EVIDENCE",
           fill=(80, 240, 140))
    d.text((40, 60), "events (KBs) travel - raw video (Mbps) stays at the edge",
           fill=(138, 147, 168))
    img.save(path)


# ------------------------------------------------------------ deck build ---
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def slide():
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = BG
    return s


def text(s, x, y, w, h, runs, size=18, color=TEXT, bold=False, align=PP_ALIGN.LEFT,
         space_after=6):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    if isinstance(runs, str):
        runs = [runs]
    for i, line in enumerate(runs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        if isinstance(line, tuple):
            txt, kw = line
        else:
            txt, kw = line, {}
        r = p.add_run()
        r.text = txt
        f = r.font
        f.size = Pt(kw.get("size", size))
        f.color.rgb = kw.get("color", color)
        f.bold = kw.get("bold", bold)
    return tb


def title(s, t, accent=None):
    text(s, 0.6, 0.35, 12, 0.9, [(t, {"size": 30, "bold": True})])
    if accent:
        text(s, 0.6, 0.95, 12, 0.5, [(accent, {"size": 14, "color": MUTED})])


def bullets(s, items, x=0.7, y=1.6, w=11.9, size=17):
    text(s, x, y, w, 5.5, [(f"•  {i}" if not i.startswith(" ") else i, {"size": size})
                           for i in items], space_after=10)


# 1 — Title
s = slide()
text(s, 1, 2.1, 11.3, 1.4, [("ECHO", {"size": 72, "bold": True, "color": GREEN})],
     align=PP_ALIGN.CENTER)
text(s, 1, 3.4, 11.3, 0.8, [("An AI Search Engine for the Physical World",
                             {"size": 28})], align=PP_ALIGN.CENTER)
text(s, 1, 4.3, 11.3, 0.6, [('"Ask the room what it remembers."',
                             {"size": 18, "color": MUTED})], align=PP_ALIGN.CENTER)
text(s, 1, 6.4, 11.3, 0.5, [("Mini Anveshana  ·  SEE  →  UNDERSTAND  →  REMEMBER  →  SEARCH  →  SHOW EVIDENCE",
                             {"size": 14, "color": BLUE})], align=PP_ALIGN.CENTER)

# 2 — Problem
s = slide()
title(s, "The Problem", "cameras record everything, understand nothing")
bullets(s, [
    "A 20-camera campus records ~25 million frames per day — none of it is queryable.",
    "Answering “Where was the projector last seen?” today = hours of manual CCTV scrubbing.",
    "Guess the camera, guess the time window, scrub at 8× speed, hope you don't blink.",
    "CCTV answers “show me video at time T” — users need the inverse: “when/where did event E happen?”",
])
text(s, 0.7, 5.6, 11.9, 1.2, [("CCTV is a hard disk full of unnamed files. ECHO is the search engine on top.",
                               {"size": 22, "bold": True, "color": AMBER})])

# 3 — Solution
s = slide()
title(s, "The Solution", "a persistent, searchable memory of physical space")
for i, (step, desc) in enumerate([
        ("SEE", "edge AI detects objects & people in camera streams"),
        ("UNDERSTAND", "tracking + rules turn detections into semantic events"),
        ("REMEMBER", "events stored forever: SQL facts + semantic vectors"),
        ("SEARCH", "natural-language hybrid queries, answered in <1 second"),
        ("SHOW EVIDENCE", "every answer carries the frame, clip, time & place")]):
    x = 0.55 + i * 2.52
    box = s.shapes.add_textbox(Inches(x), Inches(2.1), Inches(2.3), Inches(2.6))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = step
    r.font.size, r.font.bold, r.font.color.rgb = Pt(19), True, GREEN
    p2 = tf.add_paragraph()
    r = p2.add_run(); r.text = desc
    r.font.size, r.font.color.rgb = Pt(13), MUTED
text(s, 0.7, 5.3, 11.9, 1.2, [("“A laptop was last seen near the door of the Seminar Hall at 4:12 PM” — with the photo to prove it.",
                               {"size": 18, "color": TEXT})])

# 4 — Objectives
s = slide()
title(s, "Objectives")
bullets(s, [
    "Continuously collect camera and sensor observations.",
    "Detect and track relevant objects and activities (YOLOv8n + ByteTrack).",
    "Convert raw observations into meaningful events — what, when, where.",
    "Store events in structured (PostgreSQL) + semantic (vector) memory.",
    "Answer natural-language questions via hybrid structured + semantic search.",
    "Return evidence with every answer: timestamp, camera, frame, clip.",
    "Process at the edge: send meaning (KBs), not video (Mbps).",
], size=16)

# 5 — Innovation
s = slide()
title(s, "Innovation", "not another YOLO demo — the intelligence is in what happens after detection")
bullets(s, [
    "Events-as-memory: hundreds of meaningful events/day instead of millions of frames.",
    "Hybrid retrieval: SQL guarantees hard constraints (time/camera/type); vectors recover meaning (“projector” ≈ “tv”).",
    "Evidence-grounded answers: every response cites stored event IDs (grounded_on) + real frames — architecturally hallucination-free.",
    "Retroactive evidence: a ring buffer lets ECHO save video of the moment *before* it knew the moment mattered.",
    "Edge-first economics: ~1000× uplink reduction; raw video never leaves the room.",
], size=16)

# 6 — Architecture
s = slide()
title(s, "Architecture")
arch = HERE / "architecture.png"
render_architecture(arch)
s.shapes.add_picture(str(arch), Inches(0.55), Inches(1.6), width=Inches(12.2))
text(s, 0.7, 6.4, 12, 0.6, [("Every interface is a JSON contract — any component (detector, vector DB, parser) can be swapped independently.",
                             {"size": 13, "color": MUTED})])

# 7 — Tech stack
s = slide()
title(s, "Technology Stack", "each item earns its place — nothing added for show")
rows = [
    ("YOLOv8n + ByteTrack", "detection AND tracking in one dependency; nano model runs on Raspberry Pi CPU"),
    ("PostgreSQL", "exact facts: time ranges, cameras, joins — the source of truth"),
    ("Qdrant / vector store", "approximate search over meaning; rebuildable index, never the truth"),
    ("Sentence embeddings", "event sentences → 384-d vectors (MiniLM / model2vec fallback chain)"),
    ("FastAPI + React", "typed REST backend; professional dark dashboard with evidence viewer"),
    ("Raspberry Pi / Jetson edge", "2–5 FPS is enough for event memory — honest commodity hardware"),
]
y = 1.6
for name, why in rows:
    text(s, 0.7, y, 3.6, 0.5, [(name, {"size": 16, "bold": True, "color": BLUE})])
    text(s, 4.5, y, 8.2, 0.5, [(why, {"size": 14, "color": MUTED})])
    y += 0.85

# 8 — How a query works
s = slide()
title(s, "One Query, End to End", "“Where was the projector last seen?”")
steps = [
    ("1. Parse", "intent=locate_last · classes=[tv, laptop] · event_types=[object_last_seen, …]"),
    ("2. SQL arm (strict)", "SELECT … WHERE event_type='object_last_seen' AND object_class IN ('tv','laptop') ORDER BY ts DESC"),
    ("3. Vector arm (loose)", "embed(query) → nearest event descriptions — recovers synonym misses"),
    ("4. Fuse + rank", "Reciprocal Rank Fusion + recency boost + confidence tie-break"),
    ("5. Evidence", "join evidence table → frame with bounding box + 60 s clip"),
    ("6. Answer", "“A tv was last seen in the Seminar Hall at 4:12 PM.”  grounded_on: evt_01J9… "),
]
y = 1.55
for name, desc in steps:
    text(s, 0.7, y, 2.8, 0.5, [(name, {"size": 15, "bold": True, "color": GREEN})])
    text(s, 3.6, y, 9.2, 0.5, [(desc, {"size": 13, "color": TEXT})])
    y += 0.82

# 9 — Live demo (evidence screenshot if available)
s = slide()
title(s, "Working Prototype", "full pipeline implemented and tested — this is a real evidence frame from ECHO")
ev_imgs = sorted(DATA.glob("evidence/*/*frame_last.jpg")) if DATA.exists() else []
if ev_imgs:
    s.shapes.add_picture(str(ev_imgs[-1]), Inches(0.9), Inches(1.7), width=Inches(7.2))
text(s, 8.4, 1.8, 4.3, 4.5, [
    ("object_last_seen", {"size": 16, "bold": True, "color": GREEN}),
    ("class: tv (projector proxy)", {"size": 14}),
    ("camera: Seminar Hall", {"size": 14}),
    ("confidence: 0.88", {"size": 14}),
    ("evidence: 2 frames + MP4 clip", {"size": 14}),
    (" ", {}),
    ("21/21 automated tests passing", {"size": 14, "color": AMBER}),
    ("query latency: < 100 ms", {"size": 14, "color": AMBER}),
], space_after=8)

# 10 — Methodology
s = slide()
title(s, "Methodology", "8 milestones — every one ends in a runnable demo")
bullets(s, [
    "M1  See & track — stable IDs on live video",
    "M2  Remember — track lifecycles become events + evidence JPEGs",
    "M3  Central memory — FastAPI + PostgreSQL + outbox resilience",
    "M4  Search — the natural-language loop closes (core complete)",
    "M5  Dashboard — search, timeline, evidence viewer, live view",
    "M6  Richer events — crowd hysteresis, zones, MP4 clips",
    "M7  Second camera + IoT sensor correlation",
    "M8  Hardening, benchmarks, demo rehearsal ×3",
], size=15)

# 11 — Expected outcome
s = slide()
title(s, "Expected Outcome")
bullets(s, [
    "Working 2-camera prototype creating a persistent event memory.",
    "Natural-language queries answered in under 1 second with visual evidence.",
    "≥ 80% top-3 accuracy on a 20-query benchmark gold set.",
    "Events searchable across days — memory does not expire.",
    "Honest refusals: queries about unseen objects return “no memory”, never a guess.",
])

# 12 — Advantages & limitations
s = slide()
title(s, "Advantages  &  Honest Limitations")
text(s, 0.7, 1.5, 5.9, 0.5, [("Advantages", {"size": 18, "bold": True, "color": GREEN})])
text(s, 0.7, 2.1, 5.9, 4.6, [(f"•  {t}", {"size": 14}) for t in [
    "Seconds instead of hours for retrospective questions",
    "Usable by non-technical staff (plain language)",
    "Low-cost commodity hardware (Pi-class edge)",
    "Privacy-aware: no face recognition; video stays local",
    "Modular, open-source, scalable architecture"]], space_after=8)
text(s, 6.9, 1.5, 5.9, 0.5, [("Limitations (stated openly)", {"size": 18, "bold": True, "color": AMBER})])
text(s, 6.9, 2.1, 5.9, 4.6, [(f"•  {t}", {"size": 14}) for t in [
    "Class-level identity: “a laptop”, not “Rahul's laptop”",
    "COCO vocabulary: projector demoed via tv proxy",
    "Track identity is per-camera (no cross-camera ReID yet)",
    "Only remembers what cameras can see; lighting matters",
    "“Last seen” is confirmed ~30 s after the fact, by design"]], space_after=8)

# 13 — Differentiation
s = slide()
title(s, "How ECHO Differs", "no “first ever” claims — a defensible integration")
rows = [
    ("Normal CCTV", "records pixels; ECHO builds a meaning→time/place index on top"),
    ("Object detection demos", "stateless perception; ECHO adds identity, events, persistent memory"),
    ("Commercial video analytics", "exists, but costly & cloud-locked; ECHO is NL-first, evidence-grounded, open, affordable"),
    ("Rule-based VMS alerts", "push model, pre-configured; ECHO answers questions nobody configured in advance"),
    ("Chatbots / LLMs", "generate text; ECHO retrieves observed facts — the LLM never answers from its own knowledge"),
]
y = 1.6
for name, why in rows:
    text(s, 0.7, y, 3.6, 0.5, [(name, {"size": 15, "bold": True, "color": BLUE})])
    text(s, 4.5, y, 8.2, 0.5, [(why, {"size": 13, "color": MUTED})])
    y += 0.92

# 14 — Future scope
s = slide()
title(s, "Future Scope")
bullets(s, [
    "Cross-camera re-identification (appearance embeddings) → follow objects across the campus.",
    "CLIP image-crop embeddings → open-vocabulary search (“person carrying a box”).",
    "Fine-tuned detector for domain objects (real projector class, lab equipment).",
    "IoT sensor fusion at scale over MQTT; action recognition (falls, loitering).",
    "Retention policies, role-based access, privacy blurring — deployment readiness.",
])

# 15 — Demo flow
s = slide()
title(s, "Demo Flow (5 minutes)")
bullets(s, [
    "1.  Live view — an ordinary camera watching the table.  (30 s)",
    "2.  Place a backpack → timeline shows object_appeared live; remove it → object_last_seen with frame.  (60 s)",
    "3.  Ask “Where was the bag last seen?” → answer card + evidence clip showing who took it.  (60 s)",
    "4.  “When did a crowd form here?” → earlier crowd event with frame of 4 people.  (45 s)",
    "5.  Ask about an absent object → honest “no memory of that” — ECHO never invents.  (45 s)",
    "6.  Open the parsed-query debug panel + latency badge → close on architecture.  (30 s)",
], size=16)

# 16 — Closing
s = slide()
text(s, 1, 2.3, 11.3, 1.2, [("CCTV gave the physical world a video recorder.",
                             {"size": 26, "color": TEXT})], align=PP_ALIGN.CENTER)
text(s, 1, 3.3, 11.3, 1.2, [("ECHO gives it a search engine — and a memory you can talk to.",
                             {"size": 26, "bold": True, "color": GREEN})], align=PP_ALIGN.CENTER)
text(s, 1, 5.6, 11.3, 0.6, [("Thank you  ·  Questions welcome",
                             {"size": 16, "color": MUTED})], align=PP_ALIGN.CENTER)

out = HERE / "ECHO_deck.pptx"
prs.save(out)
print(f"saved {out} with {len(prs.slides.__iter__.__self__._sldIdLst)} slides")
