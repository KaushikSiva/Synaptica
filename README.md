# Agentic Research Lab

Agentic AI research system that ingests multimodal sources, stores normalized knowledge in Supabase/Postgres+pgvector, and orchestrates a LangGraph-driven multi-agent workflow (Researcher → Reviewer → Synthesizer → Verifier). A Streamlit dashboard triggers ingestion/agent runs and renders a D3.js trace of the reasoning flow.

## Requirements
- Python 3.11+
- PostgreSQL 15+ with `pgvector`

## Quickstart
```bash
cp .env.example .env
make install
make migrate  # ensure DATABASE_URL is exported
make dev      # FastAPI backend
make ui       # Streamlit frontend
```

## Tests
```bash
pytest
```

## Key Endpoints
- `POST /ingest` → run ingestion pipeline for a topic
- `POST /agents/run` → orchestrate Researcher→Reviewer→Synthesizer→Verifier
- `GET /report?session_id=...` → retrieve synthesized insights JSON
- `GET /trace?session_id=...` → fetch reasoning graph (nodes + links)
