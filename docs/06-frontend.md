# ECHO — Phase 11: React Dashboard

## 11.1 Information Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│  ECHO  ▸ Search the physical world            ● 2 cameras online     │
├──────────────────────────────────────────────────────────────────────┤
│  🔍 [ Where was the projector last seen?            ]  [Search]      │
│      suggestions: "crowd near auditorium" · "laptop today"           │
├───────────────────────────────┬──────────────────────────────────────┤
│  ANSWER CARD                  │   EVIDENCE PANEL                     │
│  "A tv was last seen in the   │   [ frame with bounding box ]        │
│   Seminar Hall at 4:12 PM"    │   ▶ play 10-sec clip                 │
│   cam_02 · near_door · 0.81   │   16:12:43 · cam_02 · Seminar Hall   │
│  ── other matches ──          │   [open full event]                  │
│  2. laptop appeared 11:05 …   │                                      │
├───────────────────────────────┴──────────────────────────────────────┤
│  EVENT TIMELINE  (filter: type ▾  object ▾  camera ▾  date ▾)        │
│  ──●────●───●─────────●───●──  (hover = thumbnail, click = detail)   │
│  16:12 tv last seen · 15:40 crowd formed · 14:05 person entered …    │
├───────────────────────────────┬──────────────────────────────────────┤
│  LIVE VIEW (per camera,       │  SYSTEM STATUS                       │
│  snapshot refresh 5 s)        │  DB ● Qdrant ● cam_01 ● cam_02 ●     │
│                               │  events today: 143 · queries: 12     │
└───────────────────────────────┴──────────────────────────────────────┘
```

## 11.2 Pages & Components

| Route | Page | Key components |
|---|---|---|
| `/` | **Search** (default, demo-first) | `SearchBar` (with example-query chips), `AnswerCard`, `ResultList`, `EvidenceViewer` (image w/ bbox overlay + `<video>` clip), `ParsedQueryDebug` (collapsible — shows filters the parser produced; judges love seeing the machinery) |
| `/timeline` | **Timeline** | `EventTimeline` (virtualized list grouped by hour), `FilterBar`, `EventChip` w/ thumbnail |
| `/events/:id` | **Event detail** | `EventHeader`, `EvidenceGallery`, `MetadataTable`, `RelatedEvents` (same track / same camera ±10 min) |
| `/objects` | **Object history** | class selector → chronological cards ("laptop: appeared 11:05 Lab2 → moved 14:30 → last seen 16:12 Seminar Hall") — a mini "story of the object" |
| `/live` | **Live view** | `CameraGrid` of snapshot `<img>` auto-refreshing every 5 s, per-camera last-event ticker |
| `/status` | **System status** | health dots (API/DB/Qdrant/cameras), counters, recent ingest rate sparkline |

## 11.3 Stack & Decisions

- **Vite + React 18 + TypeScript** — fast dev, typesafe API contracts (generate types from Pydantic via `openapi-typescript`).
- **TanStack Query** for all API calls (caching, polling for live snapshots & status: `refetchInterval: 5000`).
- **Tailwind CSS** — fast professional styling; dark theme (surveillance tools look right in dark).
- **No Redux** — server state via TanStack Query, trivial UI state via `useState`/context (Rule 3).
- `recharts` only if you add the events-per-hour chart; otherwise skip.
- Evidence bbox overlay: draw the stored bbox on a `<canvas>`/absolutely-positioned `<div>` over the image using the bbox JSON from the API (so even the raw frame without baked-in boxes can be annotated client-side).

## 11.4 Demo-Oriented UX Details

1. **Example query chips** under the search bar — guarantees a flawless demo path and shows breadth ("Where was the laptop last seen?", "When did a crowd form near the auditorium?", "What happened in Lab 2 today?").
2. **Answer card always leads with evidence** — image first, text second: reinforces the "evidence-backed" value proposition visually.
3. **Parsed-query debug panel** — toggled open during judging: proves the NL→filters pipeline is real, not a canned demo.
4. **Latency badge** on results ("answered in 240 ms from 1,432 remembered events") — quantifies the value vs hours of scrubbing.
5. Timeline auto-refresh — events appear live while someone walks in front of the camera at the stall.
