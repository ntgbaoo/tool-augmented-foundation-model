CREATE TABLE IF NOT EXISTS request_attachments (
    request_attachment_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    prompt_request_id UUID NOT NULL REFERENCES prompt_request(prompt_request_id) ON DELETE CASCADE,
    content_type TEXT NOT NULL,
    data BYTEA NOT NULL,
    kind TEXT NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP
);
