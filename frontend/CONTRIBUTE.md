# Contributing to the frontend

Setup and the chat flow are in [README.md](README.md). This file covers where a UI change goes.

Start the chatbot API before checking the page against a live stream. The UI only talks to that API.

## Where code goes

| Change                                 | Location                                                             |
| -------------------------------------- | -------------------------------------------------------------------- |
| Chat layout and message rendering      | `frontend/src/components/chat/`                                      |
| Submit, stream, and conversation state | `frontend/src/hooks/`                                                |
| HTTP and `EventSource` calls           | `frontend/src/api/`                                                  |
| Paths and event names                  | `frontend/src/constants/api.js` and `frontend/src/constants/chat.js` |
| Attachment encoding                    | `frontend/src/utils/attachments.js`                                  |

Import app modules with the `@` alias, which points at `frontend/src`. `src/App.jsx` renders `ChatPage` only.

A new stream event needs a name in `STREAM_EVENT_TYPES`, a handler in `frontend/src/api/promptStream.js`, and a reducer action in `frontend/src/hooks/chat/conversationReducer.js`. Keep the event name identical to the chatbot SSE event.

Accepted uploads are `image/png`, `image/jpeg`, `image/webp`, `text/csv`, and the audio types in `ACCEPTED_MEDIA_TYPES`. The prompt length cap in `PROMPT_MAX_LENGTH` must stay within the chatbot `PROMPT_MAX_LENGTH`.

## Checks

```bash
npm run lint --prefix frontend
npm run build --prefix frontend
```

CI runs those two commands after `npm ci`. If you add a dependency, update both `package.json` and `package-lock.json` with npm, and commit them together. Do not rewrite the lockfile for any other change.
