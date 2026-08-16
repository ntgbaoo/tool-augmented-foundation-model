CREATE TABLE IF NOT EXISTS prompt_response (
    prompt_response_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    response TEXT NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
    prompt_request_id UUID NOT NULL REFERENCES prompt_request(prompt_request_id) ON DELETE CASCADE
);
