CREATE TABLE IF NOT EXISTS prompt_request (
    fingerprint_id TEXT NOT NULL,
    prompt_request_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    conversation_id UUID DEFAULT gen_random_uuid(),
    prompt TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'processing',
    error_message TEXT,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP
);

ALTER TABLE prompt_request ADD COLUMN IF NOT EXISTS conversation_id UUID DEFAULT gen_random_uuid();
ALTER TABLE prompt_request ADD COLUMN IF NOT EXISTS fingerprint_id TEXT NOT NULL DEFAULT '';
