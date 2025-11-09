CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  title TEXT,
  url TEXT,
  source TEXT,
  modality TEXT,
  content TEXT,
  meta JSONB,
  created_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS embeddings (
  doc_id UUID REFERENCES documents(id) ON DELETE CASCADE,
  chunk_id TEXT,
  embedding vector(384),
  chunk TEXT,
  PRIMARY KEY (doc_id, chunk_id)
);

CREATE TABLE IF NOT EXISTS agent_messages (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  session_id TEXT,
  agent_role TEXT,
  message JSONB,
  created_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS insights (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  session_id TEXT,
  topic TEXT,
  payload JSONB,
  created_at TIMESTAMPTZ DEFAULT now()
);
