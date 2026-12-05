# AGENTS.md

This file is for AI coding agents that are asked to install, run, inspect, or
change Augmentum. Read it before changing code. The full development standards
are in [CLAUDE.md](CLAUDE.md). User guides are in [docs/README.md](docs/README.md).

## What Augmentum is

Augmentum is a self-hosted AI server. It runs local language models, provides a
web interface, and exposes OpenAI, Ollama, and Anthropic-compatible APIs. One
SQLite database stores chat, memory, characters, documents, code, and settings.
It is multi-tenant and designed to run on a private machine or a small network.

The stack is Python 3.11, FastAPI, SQLite through aiosqlite, vanilla JavaScript,
and Docker Compose. The application has about 1,200 routes across 110 route
modules, 7 dispatch modes in the mode enum (5 are selected by the classifier),
and 35 documented subsystems.

## Install and run

Docker with Compose v2 is required.

### A: Clone and use the setup wizard

```bash
./setup.sh
./start.sh -d
```

On Windows, use `setup.bat` and `start.bat`. The setup wizard writes `.env` and
`.augmentum.conf`. A Standard install uses prebuilt images. A Contributor
install adds `compose.dev.yaml` and builds the image on the first start.

### B: Pull the prebuilt images

The one-line installer is CPU-only and also fetches the SearXNG settings file
that the stack bind-mounts:

```bash
curl -fsSL https://raw.githubusercontent.com/AugmentumHQ/Augmentum/main/install/install.sh | bash
```

Use the setup wizard for GPU or optional services.

### After first start

- Open `http://localhost:6100/ui` or `https://localhost:6443`.
- The first account becomes the administrator. Registration closes after that.
- The health check is `curl -sf http://localhost:6100/`.
- Logs: `docker compose logs -f augmentum`.
- Stop: `./start.sh down`.
- Rebuild after dependency or Dockerfile changes: `./start.sh build`.

The service binds to `127.0.0.1` by default. Only set
`AUGMENTUM_BIND_HOST=0.0.0.0` when the user wants LAN access. If you do, tell
them to create the administrator account before any other device reaches the
service.

## Codebase map

| Area | Location |
| --- | --- |
| HTTP and WebSocket routes | `augmentum/proxy/*_routes.py`; routers are registered in `augmentum/proxy/server.py` |
| Request classifier and modes | `augmentum/classifier/`; handlers under `augmentum/modes/` |
| Coder | `augmentum/coder/` and `augmentum/modes/coder/` |
| Companion runtime | `augmentum/companion_runtime/` |
| Model serving and providers | `augmentum/models/` |
| Database, migrations, settings | `augmentum/state/` |
| Tools and the `/v1/tools` surface | `augmentum/tools/` and `augmentum/proxy/atp_routes.py` |
| Fabric peering | `augmentum/fabric/` |
| Connect calls and threads | `augmentum/connect/` and `augmentum/calling/` |
| Knowledge packs | `augmentum/knowledge/` |
| Web interface | `ui/scripts/` and `ui/index.html` |

To find a route, search `augmentum/proxy/*_routes.py` for the URL. To find a
setting, search `augmentum/config.py`. Many features have their own package
under `augmentum/<name>/`.

## Change rules

- Every user-owned table has a `user_id` column. Every store method that reads
  or writes user data takes a keyword-only `user_id` argument and scopes the
  query when it is set. Route handlers pass `request.scope.get("user").id`.
- Persist data on the server. Browser local storage is only a cache.
- A new table needs a numbered migration in `augmentum/state/migrations/`.
- A new route module must be registered in `augmentum/proxy/server.py`.
- A new setting must be added to `augmentum/config.py` and registered for the
  web interface in `augmentum/proxy/config_routes.py`.
- Settings are stored in `app_settings` for install-wide values and
  `user_settings` for per-user values through `SettingsStore`.
- Python uses `from __future__ import annotations` and must pass ruff. The web
  interface uses plain ES modules without a framework.
- Do not silently choose a model, provider, or voice for the user. Expose the
  choice.
- Check the full path of a change. Routes, storage, the web interface, and the
  companion can all depend on the same code.

## Tests and lint

```bash
python -m pytest tests/ -x
ruff check augmentum/
```

Some tests need a running server, Docker, a model, or external services. Report
which tests could not run instead of treating an unavailable service as a code
failure. The project is a beta and the test suite does not replace a real
deployment check.

## Answering questions about Augmentum

- For features, start with the [README](README.md) and
  [docs/README.md](docs/README.md).
- For internals, read the subsystem package under `augmentum/<name>/` and the
  matching section in [docs/subsystems.md](docs/subsystems.md).
- For API questions, read [docs/external-api.md](docs/external-api.md).
- Be direct about maturity. Augmentum is developed and self-tested by its
  author, has not had an external security audit, and some features are opt-in
  beta.
