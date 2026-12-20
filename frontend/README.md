# Frontend

React chat UI for the chatbot API. The page submits a prompt, opens a server-sent event stream, and renders tool progress and the assistant reply.

The dev server listens on port **5173**. It calls the API at `VITE_API_BASE_URL`, which defaults to `http://localhost:8000`.

## Prerequisites

- Node.js **24**
- The chatbot API running and allowing `http://localhost:5173` in `CORS_ALLOWED_ORIGINS`

## Setup

From the repository root:

```bash
npm ci --prefix frontend
cp frontend/.env.example frontend/.env
```

| Variable            | Description                                                                             |
| ------------------- | --------------------------------------------------------------------------------------- |
| `VITE_API_BASE_URL` | Chatbot API origin. Default `http://localhost:8000`.                                    |
| `VITE_BASE_PATH`    | Vite `base` path. Default `/`. Set this when the built files are served from a subpath. |

Do not commit `.env`.

`npm ci` installs the exact tree in `package-lock.json`. Change that lockfile only when `package.json` dependencies change, and keep the two files in sync. CI fails when they drift.

## Run

```bash
make frontend
```

That runs `npm run dev` in `frontend/`. Open http://localhost:5173. The dev server reloads on file changes. Stop it with Ctrl+C.

The page is one chat conversation:

1. The composer accepts text plus image, CSV, and audio attachments. A recording is sent as audio with a short stand-in prompt.
1. `POST /prompt/submit` sends the text, a browser fingerprint, the current `conversation_id`, and base64 media.
1. `EventSource` follows `GET /prompt/stream?prompt_request_id=...`.
1. The UI handles `tool_call`, `response_delta`, `complete_response`, and `failed`.

A new chat clears the local conversation. The API still owns the stored history.

## Checks

CI installs with `npm ci`, then lints and builds:

```bash
npm run lint --prefix frontend
npm run build --prefix frontend
```

`npm run preview --prefix frontend` serves the production build locally.

UI changes are described in [CONTRIBUTE.md](CONTRIBUTE.md).
