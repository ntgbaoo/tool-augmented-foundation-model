CREATE TABLE IF NOT EXISTS inference_response (
    inference_response_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    inference_request_id UUID NOT NULL UNIQUE REFERENCES inference_request(inference_request_id) ON DELETE CASCADE,
    model_specific_inference_response JSONB,
    has_failure BOOLEAN NOT NULL DEFAULT FALSE,
    failure_reason TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
