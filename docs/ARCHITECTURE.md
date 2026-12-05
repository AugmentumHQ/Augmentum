# Augmentum architecture

This page gives a short technical model of Augmentum for a new contributor.
For subsystem details, see [subsystems.md](subsystems.md). For the shared
substrates and how features connect, see
[integration-weave.md](integration-weave.md).

## What the server is

Augmentum is a FastAPI application backed by SQLite. It accepts requests from
the web interface, external API clients, messaging clients, and paired Fabric
instances. It chooses a processing mode, prepares the prompt and context for
that mode, calls a model backend, and streams the result back to the caller.

The application also owns the web interface, authentication, user and tenant
data, model management, tool execution, the coder workspaces, media and cast
surfaces, and the optional companion runtime.

## Request flow

1. A client sends a request to an HTTP or WebSocket route under
   `augmentum/proxy/`.
2. ASGI middleware authenticates the request and attaches the current user to
   `request.scope["user"]`. It also applies rate limits and CSRF checks.
3. The classifier in `augmentum/classifier/router.py` selects a mode. An
   explicit model prefix or `X-Augmentum-Mode` header wins. Otherwise the
   classifier uses system-prompt patterns, content heuristics, and session
   history, and falls back to passthrough.
4. The selected handler under `augmentum/modes/` builds the prompt, recalls
   memory or knowledge when the mode allows it, exposes the tools the mode
   permits, and selects a backend.
5. The model layer sends the request to a local `llama-server` slot, an
   Ollama server, an OpenAI-compatible provider, an Anthropic-compatible
   provider, or a Fabric peer.
6. The response streams back through the same route as NDJSON, server-sent
   events, or WebSocket frames, depending on the client surface.

## The five routed modes

The classifier returns five modes.

| Mode | Location | Purpose |
| --- | --- | --- |
| Passthrough | `augmentum/modes/passthrough/` | Sends the request to the model with the standard context bundle and automatic tools. This is the default for simple requests. |
| Analytical | `augmentum/modes/analytical/` | Runs the UARF reasoning pipeline: assess, identify, relevant, apply, verify, conclude. The pipeline can search, fetch, run code, and verify math. |
| Narrative | `augmentum/modes/narrative/` | Runs long-form story and roleplay sessions with character cards, world state, plot threads, and a lorebook. |
| Agentic | `augmentum/modes/agentic/` | Plans and executes a multi-step task and produces artifacts such as documents, slide decks, spreadsheets, charts, and ebooks. |
| Coder | `augmentum/modes/coder/` and `augmentum/coder/` | Runs a plan and act loop in a per-workspace Docker container with file tools, shell tools, git, tests, a browser, and permission checks. |

There are two additional dispatch paths that the classifier does not choose on
its own:

- **Direct** (`d/`) sends the request to the model without Augmentum context,
  memory, knowledge, or tools. It is available for clients that want a plain
  OpenAI-compatible proxy.
- **Companion direct** is used internally when the optional companion runtime
  is enabled. It is not part of the public request-mode set.

A client can force a mode with a model name prefix such as `a/llama3` or
`c/llama3`, or with `X-Augmentum-Mode: analytical`. The header takes priority
over the prefix.

## Model layer

`augmentum/models/llama_server_manager.py` manages local `llama-server`
processes. The design uses three slots:

- Slot A is the primary chat, coder, or agentic model.
- Slot B is a utility model used for summarization, memory consolidation,
  titles, and similar background work. It is idle by default.
- Slot C is a small classifier and vision model that stays resident.

`augmentum/models/provider_registry.py` routes requests to local slots, Ollama,
OpenAI-compatible providers, Anthropic-compatible providers, or Fabric peers.
The same registry is used by the OpenAI, Ollama, and Anthropic routes.

## Shared substrates

Most features build on a small number of shared layers:

- **Identity.** Authentication is handled by `augmentum/auth/`. Passwords are
  hashed with Argon2id. Sessions use opaque tokens. The middleware attaches the
  current user to each request, and storage functions scope queries by
  `user_id`.
- **Memory.** The memory system combines SQLite, vector search, and full-text
  search. Chat, narrative, documents, coder history, and the companion use the
  same memory services rather than separate stores.
- **Actions and tools.** Tools are registered in `augmentum/tools/`. The
  registry tracks each tool's schema, health, and surface exposure. The
  `/v1/tools` endpoint exposes a curated set of 40 tools to external clients.
- **Fabric.** `augmentum/fabric/` pairs instances and routes capability
  requests over signed envelopes. It supports seven capability kinds: LLM
  inference, image generation, text to speech, speech to text, knowledge
  search, code execution, and cast rendering. Fabric is off by default.
- **Cast.** `augmentum/cast/` sends a surface to a browser, TV, or phone and
  keeps subscribers on the same user session.
- **Companion.** `augmentum/companion_runtime/` is an optional autonomous layer
  that can dispatch other modes as sub-tasks. It is off by default.

## Persistence

The server uses one SQLite database through `aiosqlite`.

- `augmentum/state/migrations/` contains numbered SQL migrations. They run in
  order at startup. The current schema has 328 migration files.
- `augmentum/state/backends/sqlite.py` opens the database, manages the
  connection, and loads the sqlite-vec extension.
- `augmentum/state/manager.py` exposes the state manager through
  `request.app.state.state_manager`.
- `augmentum/state/settings_store.py` stores install-wide settings in
  `app_settings` and per-user settings in `user_settings`.

Every user-owned table has a `user_id` column. Every store method that reads or
writes user data accepts a keyword-only `user_id` argument and adds it to the
query when it is set. There are 203 user-scoped tables in the current schema.
The authentication middleware supplies the user, route handlers pass the value
to the store, and per-session caches key on `(user_id, session_id)`.

## Sandboxing and Docker

The Python executor and the coder workspaces are separate containers.

- The executor runs with a read-only filesystem, no network, dropped Linux
  capabilities, a 1 GB container memory limit, a 64-process limit, and a
  256 MB per-process memory limit.
- A coder workspace is a per-user container with its own filesystem,
  permission policy, and tooling profile.
- The Augmentum container does not mount the Docker socket. It sends Docker API
  calls through `tecnativa/docker-socket-proxy`, which has an explicit
  endpoint allowlist.

## Streaming

HTTP streaming uses NDJSON or server-sent events. WebSocket routes use
structured JSON frames. The client surfaces show at least three states while a
model is working: waiting for the first token, thinking, and responding.
Local `llama-server` sessions can also restore or replay a saved KV prefix so a
follow-up turn does not have to prefill the whole conversation again.

## Directory map

```text
augmentum/
  auth/          authentication and request identity
  classifier/    mode selection and complexity analysis
  coder/         workspace containers, file tools, permissions, reviews
  companion_runtime/ optional autonomous companion
  fabric/        peer pairing and capability routing
  knowledge/     offline knowledge packs and retrieval
  memory/        embeddings, recall, consolidation
  modes/         request-mode handlers
  models/        llama-server slots and provider registry
  proxy/         FastAPI application and route modules
  state/         SQLite schema, migrations, settings, backups
  tools/         tool registry and tool implementations
  ui/            web interface (outside this package)
  voice/         speech input and output helpers
```

## Where to read next

- [Subsystems](subsystems.md): deeper coverage of each subsystem.
- [Integration weave](integration-weave.md): how the shared layers connect.
- [Security model](security_model.md): threat model and security patterns.
- [Testing](testing.md): test rules and commands.
- [Contributing](../CONTRIBUTING.md): how to propose and land a change.
- [CLAUDE.md](../CLAUDE.md): invariants and coding conventions.
