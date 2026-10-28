CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS networkX_function_doc_vector_store (
    document_embedding_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    function_name TEXT NOT NULL UNIQUE,
    function_document TEXT NOT NULL,
    embedding vector(768) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP
)
