# Contributing to the chatbot

Setup and day-to-day commands are in [README.md](README.md). This file covers adding an agent tool.

Run the API and worker before a manual prompt:

```bash
make chatbot-api
make chatbot-worker
```

## Add a tool

1. Add a class under `chatbot/src/service/llm/tool/definitions/`.
1. Subclass `BaseToolDefinition`. The input model must include the user-facing `reason` field from `RuntimeAwareToolInput`.
1. Implement `execute`. Return a LangGraph `Command`. Read attached media and graphs from the runtime repositories instead of taking raw bytes from the model.
1. Register the instance in `ToolRegistry.get_tools` in `chatbot/src/service/llm/tool/registry.py`.
1. Add a unit test under `chatbot/test/unit_test/service/llm/tool/`.

`chatbot/src/tasks/__init__.py` must keep importing `prompt_task`. The worker discovers tasks through that import. A new tool does not add a Celery task. `process_prompt_request` builds the tool list from the registry.

A new agent profile is a class decorated with `@register_agent_runtime_config` under `chatbot/src/service/llm/config/`. Point `ORCHESTRATOR_AGENT_RUNTIME_CONFIG` at that name.

If the tool searches NetworkX docs, rebuild the index after the API is up:

```bash
curl -X POST http://localhost:8000/embedding/reset
```

## Checks

```bash
uv run --project chatbot pytest chatbot/test/ -q
uv run --project chatbot mypy --config-file chatbot/pyproject.toml chatbot/src
uv run --project chatbot ruff check --config chatbot/pyproject.toml chatbot
uv run --project chatbot ruff format --check --config chatbot/pyproject.toml chatbot
```

Coverage must stay at or above 90%. Pre-commit runs Ruff, mypy, and the chatbot unit tests for changes under `chatbot/`.
