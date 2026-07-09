# Signal Mentor — Hormozi-style Strategic Advisor

A full-stack **style-inspired** mentor assistant grounded in your uploaded Alex Hormozi JSON sources (YouTube transcripts + books). It uses **hybrid retrieval** (BM25 + dense) with **reranking**, then generates direct, framework-driven answers with citations.

> This assistant is inspired by public frameworks and communication patterns. It is **not** Alex Hormozi and never claims private access, memories, or identity.

## What you get

- JSON document loader for YouTube + book corpora
- Speaker attribution heuristics for multi-person transcripts (keeps Hormozi teaching turns)
- Hybrid retrieval: BM25 keyword + dense semantic search
- Reranking layer (cross-encoder when available, strong hybrid fallback otherwise)
- FastAPI chat API with citations, grounding flag, retrieved chunks
- Next.js mentor chat UI with source panel + loading states

## Data layout

```
Transcription-youtube-json/
  AlexHormozi/     # YouTube transcript JSON files
  books/           # $100M Offers, $100M Leads, $100M Money Models
```

### Expected shapes

**YouTube**
```json
{ "title": "...", "language": "English", "content": [{ "paragraph": 1, "text": "..." }] }
```

**Books**
```json
{
  "document_id": "book_100m_leads",
  "title": "$100M Leads",
  "author": "Alex Hormozi",
  "chapters": [{
    "chapter_id": "ch_01",
    "chapter_title": "...",
    "summary": "...",
    "sections": [{
      "section_id": "ch_01_sec_01",
      "text": "...",
      "page_start": 8,
      "page_end": 9,
      "quotes": ["..."]
    }]
  }]
}
```

## Architecture

```
JSON sources
   → DocumentLoader (+ speaker attribution)
   → processed chunks (data/processed)
   → BM25 index + Dense index
   → merge candidates
   → rerank
   → LLM generation (or offline grounded fallback)
   → answer + citations + grounding
```

## Quick start

### 1) Backend

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# optional: copy env and add your key for full mentor generation
cp ../.env.example ../.env

# build indexes from JSON
python scripts/build_index.py --force --local-embeddings

# run API
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Without `OPENAI_API_KEY`, chat still works: hybrid retrieval runs and returns a grounded offline answer with citations.

### 2) Frontend

```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

## API

| Endpoint | Description |
|---|---|
| `GET /api/health` | Index status |
| `GET /api/sources` | Corpus stats |
| `POST /api/chat` | Mentor chat |
| `GET /api/search?q=` | Raw retrieval debug |
| `POST /api/index/rebuild` | Rebuild indexes |

### Chat response shape

```json
{
  "answer": "...",
  "citations": ["book_100m_offers#ch_02#ch_02_sec_01"],
  "grounded": true,
  "confidence": 0.81,
  "retrieved_sources": [
    {
      "id": "book_100m_offers#ch_02#ch_02_sec_01",
      "source": "ACQUISITION.COM VOLUME I: $100M OFFERS",
      "page": 34
    }
  ],
  "retrieved_chunks": [],
  "fallback": false
}
```

## Speaker attribution

YouTube JSON has no speaker labels. For interviews / multi-person videos the loader:

1. Detects conversation mode from title + dialogue cues
2. Scores each chunk for Hormozi-likelihood (framework language, first-person teaching, guest cues)
3. Prefers primary-speaker chunks in the index; soft-filters low-confidence guest turns

## Evaluation

Run the quality suite (retrieval + grounding + citations + tone + chunk quality):

```bash
cd backend
source .venv/bin/activate
python eval/run_eval.py --fail-under 0.80
```

Report is written to `data/logs/eval_report.json`.

### Metrics
- **hit@k / MRR / term recall** — did the right knowledge surface?
- **source_hit@k** — expected book/transcript family present?
- **grounded accuracy / refusal accuracy** — answer only when evidence exists
- **citation precision & coverage** — cited IDs must be retrieved IDs
- **mentor tone** — framework + practical structure
- **avg chunk quality** — primary-speaker / framework-dense chunks preferred
- **typo pass rate** — misspelled queries still retrieve correctly


## Non-goals (this version)

- PDF upload / OCR
- Transcript scraping
- Web crawling
- Identity impersonation

## Suggested next upgrades

- Add official blog / newsletter JSON under a new loader type
- Swap TF-IDF dense backend for OpenAI / sentence-transformers embeddings
- Add an eval set of questions with expected citation IDs
