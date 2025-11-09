# Agentic Research Lab

Multi-agent RAG stack for autonomous research on topics like “visual SLAM.” Four collaborative roles—Researcher, Reviewer, Synthesizer, Verifier—coordinate via LangGraph to ingest literature, critique findings, and produce verifiable insights with live visualizations.

---

## 🧠 Core Concept

Autonomous roles collaborate through an Agent-to-Agent reasoning chain. Each role reads, critiques, synthesizes, or validates scientific knowledge so research teams get structured, traceable insights instead of opaque reports.

---

## ⚙️ Architecture Overview

| Layer | Technology | Purpose |
|-------|------------|---------|
| Language | Python 3.11 + asyncio | Main runtime for FastAPI + Streamlit |
| API Framework | FastAPI (`backend/app.py`) | REST endpoints: `/ingest`, `/agents/run`, `/report`, `/trace` |
| Agent Orchestration | LangGraph + custom roles (`backend/agents/*`) | Defines Researcher → Reviewer → Synthesizer → Verifier workflow |
| Protocol | Internal A2A JSON envelopes | Roles exchange messages via LangGraph state |
| LLM Router | `backend/llm/router.py` | Routes each role to the configured provider/model |
| Vector Storage | Supabase (Postgres + pgvector) | Stores normalized docs, chunk embeddings, agent messages |
| Embeddings | Sentence-Transformers (`all-MiniLM-L6-v2`) | Local embeddings for retrieval |
| Document Fetchers | HTTPX clients (arXiv, OpenAlex, You.com, YouTube transcripts) | Async ingestion pipeline |
| Config | `.env` + `python-dotenv` | Provider keys, base URLs, Supabase creds |

---

## 🧩 Agents & Providers

| Role | Default Provider | Example Model | Purpose |
|------|------------------|---------------|---------|
| Researcher | OpenAI-compatible | `gpt-4o-mini` | Reads sources, extracts claims |
| Reviewer | OpenAI-compatible (Groq etc.) | `llama-3.1-70b-versatile` | Critiques logic, checks evidence |
| Synthesizer | Gemini API | `gemini-1.5-pro` | Merges ideas into insights |
| Verifier | OpenAI-compatible | `gpt-4o-mini` / `grok-2` | Validates citations & confidence |

All mappings are set via `.env` or the Streamlit “Assign Providers” panel.

---

## 🗃️ Data Sources

- You.com API – general web/news
- arXiv – robotics + AI preprints
- OpenAlex – peer-reviewed papers with DOIs
- YouTube Transcript API – autotranscribed lectures
- (Extensible: Hugging Face, Papers with Code, etc.)

Normalized documents are chunked, embedded, and persisted to Supabase for future retrieval.

---

## 🎨 Frontend (Streamlit)

| Component | Tech | Purpose |
|-----------|------|---------|
| UI | Streamlit (`frontend/streamlit_app.py`) | Dashboard + controls |
| Agent Timeline | D3 (iframe) | Shows role hand-offs & messages |
| Knowledge Source Map | Plotly | Visualizes ingested sources + citations |
| Styling | Tailwind-inspired CSS, Inter font | Dark/light aware |
| Video Demo | QuickTime + FFmpeg (guide in README) | Show workflow end-to-end |

---

## 🔄 Pipeline Flow

```
User Input
   ↓
POST /ingest
   → Fetch You.com + arXiv + OpenAlex + YouTube
   → Normalize records, store in Supabase (docs + embeddings)
   → Streamlit displays previews + Knowledge Source Map

POST /agents/run
   → LangGraph roles (Researcher → Reviewer → Synthesizer → Verifier)
   → Each agent retrieves via pgvector, routes to configured LLM
   → Results stored to Supabase (messages, insights, critiques)

GET /report + /trace
   → Streamlit renders collective insight report + D3 reasoning graph
```

---

## 🛠️ Getting Started

```bash
git clone <repo>
cd agentic-research-lab
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` with:

```
BACKEND_URL=http://localhost:8000
SUPABASE_URL=...
SUPABASE_SERVICE_KEY=...
OPENAI_COMPAT_API_KEY=...
GEMINI_API_KEY=...
YOUCOM_API_KEY=...
YOUTUBE_API_KEY=...
```

Run services:

```bash
uvicorn backend.app:app --reload --port 8000
streamlit run frontend/streamlit_app.py
```

---

## 📁 Project Structure

```
backend/
  app.py
  agents/
  ingestion/
  llm/
  rag/
  static/
frontend/
  streamlit_app.py
requirements.txt
README.md
```

---

## ✅ Status / Ideas

- [x] Multi-source ingestion (You.com, arXiv, OpenAlex, YouTube)
- [x] LangGraph agent pipeline with per-role providers
- [x] Supabase document + embedding storage
- [x] Streamlit dashboard with live visualizations
- [ ] Add more data sources (HF Hub, PapersWithCode)
- [ ] Refine Knowledge Source Map
- [ ] Production deployment guide
- [ ] Automated evaluation/tests

---

## 📄 License

MIT (or your chosen license).

---

Contributions welcome—file issues or PRs if you add data sources, models, or visualizations!
