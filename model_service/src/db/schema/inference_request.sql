CREATE TABLE IF NOT EXISTS inference_request (
    inference_request_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    status TEXT NOT NULL DEFAULT 'processing' CHECK (status IN ('processing', 'succeed', 'failed')),
    model_id TEXT NOT NULL,
    model_specific_inference_request JSONB NOT NULL,
    origin TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
