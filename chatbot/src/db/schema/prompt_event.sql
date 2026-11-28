CREATE TABLE IF NOT EXISTS prompt_event (
    prompt_request_id UUID NOT NULL REFERENCES prompt_request(prompt_request_id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    event JSONB NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (prompt_request_id, seq)
);
