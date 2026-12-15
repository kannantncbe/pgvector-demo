CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS demodocuments (
    id        BIGSERIAL PRIMARY KEY,
    content   TEXT NOT NULL,
    embedding VECTOR(384)
);

CREATE INDEX IF NOT EXISTS demodocuments_embedding_idx
ON demodocuments USING hnsw (embedding vector_cosine_ops);