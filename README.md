<p align="center">
  <img src="ui/icons/icon-192.png" alt="Augmentum logo" width="96" height="96">
</p>

# Augmentum

Augmentum is a self-hosted AI server. It runs a language model on your own
hardware, provides a web interface, and exposes OpenAI, Ollama, and
Anthropic-compatible APIs. Chat, voice, code, documents, media, and memory
share one local SQLite database.

You can run it on one computer for yourself, or create separate accounts for
other people on the same machine. The default install listens only on
localhost. Network access is an explicit choice.

## Requirements

- Docker Engine with Docker Compose v2.
- Linux on x86_64, Windows 10 or 11 with WSL2, or macOS.
- An NVIDIA GPU is optional. It is required only for the GPU image and local
  image generation.
- Enough disk space for the container images and the models you choose. The
  images are several GB; model files can be much larger.
- Enough RAM for the model you load. A small model can run on a CPU-only
  machine; larger models need more memory.

The published container images are `linux/amd64`. On Apple Silicon they run
through emulation, or through a Rosetta-accelerated Colima VM created by the
one-line installer. On ARM Linux they run through QEMU and are slower.

## Install

### Option 1: setup wizard from a clone

This is the recommended path when you have the repository. It lets you choose
CPU or GPU, speech services, and optional services.

```bash
git clone https://github.com/AugmentumHQ/Augmentum augmentum
cd augmentum
./setup.sh
```

On Windows PowerShell:

```powershell
git clone https://github.com/AugmentumHQ/Augmentum augmentum
cd augmentum
.\setup.bat
```

The wizard writes `.env` and `.augmentum.conf`, then asks whether to start
Augmentum. The default answer is yes. If you answer no, start it later with
`./start.sh -d` or `start.bat -d`.

The wizard can install from a prebuilt image (Standard) or build the image
from source (Contributor). Standard is the normal choice. Contributor adds
`compose.dev.yaml`, which bind-mounts the source tree for development. The
wizard also offers to mount a directory of GGUF models; press Enter to skip it
if you do not have one.

### Option 2: pull-only installer

The one-line installer is CPU-only. It bootstraps Docker, Colima, or WSL2 when
needed, fetches the Compose file and the SearXNG configuration, pulls the CPU
image, and starts the stack.

```bash
curl -fsSL https://raw.githubusercontent.com/AugmentumHQ/Augmentum/main/install/install.sh | bash
```

On Windows, run PowerShell as Administrator:

```powershell
irm https://raw.githubusercontent.com/AugmentumHQ/Augmentum/main/install/install.ps1 | iex
```

Use the setup wizard instead when you need the GPU image or optional services.

### Option 3: manual Docker Compose install

The base stack bind-mounts `./config/searxng`. SearXNG needs the settings file
before the stack starts, so create the directory and download the file as part
of the install. Without it, search and browsing can return errors.

CPU image:

```bash
mkdir augmentum
cd augmentum
curl -fsSLO https://raw.githubusercontent.com/AugmentumHQ/Augmentum/main/compose.yaml
mkdir -p config/searxng
curl -fsSL -o config/searxng/settings.yml \
  https://raw.githubusercontent.com/AugmentumHQ/Augmentum/main/config/searxng/settings.yml
echo "AUGMENTUM_VARIANT=cpu" > .env
docker compose pull
docker compose up -d
```

GPU image:

```bash
mkdir augmentum
cd augmentum
curl -fsSLO https://raw.githubusercontent.com/AugmentumHQ/Augmentum/main/compose.yaml
curl -fsSLO https://raw.githubusercontent.com/AugmentumHQ/Augmentum/main/compose.gpu.yaml
mkdir -p config/searxng
curl -fsSL -o config/searxng/settings.yml \
  https://raw.githubusercontent.com/AugmentumHQ/Augmentum/main/config/searxng/settings.yml
cat > .env <<EOF
AUGMENTUM_VARIANT=gpu
COMPOSE_FILE=compose.yaml:compose.gpu.yaml
EOF
docker compose pull
docker compose up -d
```

The bundled engine is a managed `llama-server` process. It downloads and loads
GGUF models from the web interface. To use Ollama, LM Studio, or another
OpenAI-compatible server instead, set `AUGMENTUM_DEFAULT_BACKEND` in `.env` or
use Settings > Manage Providers after the first login.

### If a Docker pull fails

A DNS timeout or TLS handshake error during `docker compose pull` is usually
temporary. Run the pull again; Docker keeps the layers it already downloaded.
The one-line installer retries automatically.

On Windows with WSL, a pull started over SSH can fail with a credential helper
error such as `A specified logon session does not exist`. Run the pull from a
signed-in desktop session, or use a temporary Docker configuration with no
credential store:

```bash
mkdir -p /tmp/augmentum-docker
printf '{}\n' > /tmp/augmentum-docker/config.json
DOCKER_CONFIG=/tmp/augmentum-docker docker compose pull
```

### First login

Open `https://localhost:6443` and accept the local certificate warning once, or
use plain HTTP at `http://localhost:6100/ui`.

The first account you create becomes the administrator. Registration closes
after that. The administrator can create more accounts from Settings > Users.

If you set `AUGMENTUM_BIND_HOST=0.0.0.0` before the first login, create the
administrator account immediately. Until that account exists, anyone who can
reach the service can claim the administrator slot.

### HTTPS and other devices

Caddy serves HTTPS on port 6443 with a local certificate authority. Plain HTTP
remains available on port 6100. Some browser features, including the microphone,
camera, push notifications, and casting, require HTTPS that the device trusts.

To install the certificate on a phone, tablet, or another computer:

- Open Settings > Trust server certificate and follow the instructions for
  that operating system.
- Or download the certificate from `/caddy-root-ca`, or the Apple profile from
  `/caddy-root-ca.mobileconfig`, and add it to the device's trusted roots.

This is a one-time step per device. Once the device trusts the local root, all
Augmentum HTTPS origins on that network use the same trust.

To reach Augmentum from outside the local network, use Connect after setup.
Connect can plan a Tailscale Funnel or Cloudflare tunnel. The install wizard
does not configure those tunnels.

## What it does

### Request modes

The web interface and native chat path use a classifier to choose a processing
mode. External `/v1` clients that authenticate with an API key default to
Direct mode and opt into another mode with a model prefix or an
`X-Augmentum-Mode` header.

| Mode | Prefix | What it does |
| --- | --- | --- |
| Passthrough | `p/` | Sends the request to the model with the standard context bundle. This is the default for simple requests. |
| Analytical | `a/` | Runs the UARF reasoning pipeline: assess, identify, relevant, apply, verify, conclude. It can search, fetch, run code, and verify math. |
| Narrative | `n/` | Runs a long-form story or roleplay session with character cards, world state, plot threads, and a lorebook. |
| Agentic | `g/` | Plans and executes a multi-step task, then produces documents, slide decks, spreadsheets, charts, or ebooks. |
| Coder | `c/` | Runs the coding agent in a Docker workspace. |
| Direct | `d/` | Sends the request to the model without memory, knowledge, tools, or other Augmentum context. This mode must be requested explicitly. |

The classifier returns the five routed modes. Direct is never classifier output;
external API-key clients use it by default unless they request another mode. The
companion path is internal to the optional companion runtime.

The OpenAI and Ollama routes accept the header and model prefixes. For example,
a model name of `a/llama3` routes that request through the analytical mode, and
`c/llama3` routes it through the coder mode. The Anthropic route is an adapter
for Claude Code and other Anthropic clients; its tool-bearing requests go
directly to the selected backend.

### Coder

Coder runs inside a per-workspace Docker container. It can read and write files,
run shell commands and tests, use git, control a browser, and preview a running
development server. Workspaces keep their files and context between sessions.
Each workspace has its own permission policy.

The workspace tooling profiles are `standard`, `power`, `browser`, `pentest`,
and `creative`. The agent can also dispatch sub-agents for exploration or
implementation work.

### Voice

The default speech-to-text engine is Moonshine, which runs locally and supports
English streaming. The multilingual option is a Speaches container running
faster-whisper.

The default text-to-speech engine is Kokoro, which runs on the CPU. Optional
local engines include Pocket TTS, Chatterbox, Chatterbox Turbo, Fish Speech,
Qwen3 TTS, and Sesame CSM. Sesame CSM runs the base model by default. Fine-tuned
voices are opt-in and are not part of the public release.

The voice pipeline includes voice activity detection, turn detection, optional
denoising, a pronunciation lexicon, and lip sync for the 3D avatar. You can
train a personal wake word from recorded samples.

### Knowledge packs

Knowledge packs are offline reference collections. The server supports Kiwix
ZIM archives and Augmentum's own `.augpack` format, which uses SQLite, vector
search, and full-text search. Packs can be downloaded from the Kiwix catalog or
imported from PDF, EPUB, Markdown, text, HTML, JSON, CSV, SQLite, or ZIP files.

A pack can be attached to a chat session. The response shows which sources were
used, and the source can be opened in the Browse panel.

### Tools and MCP

The `/v1/tools` endpoint exposes 40 tools to external clients. The set includes
web search, web fetch, research, Python execution, math verification, document
parsing, memory recall and store, browser control, image search, OCR, chart and
document creation, and a per-user sandbox shell.

Augmentum is also an MCP server and an MCP client. External MCP tools can be
added to chat and coder, and other MCP clients can use Augmentum's tools and
memory.

### Images, media, and devices

- Local image generation is available with the GPU image. Cloud image
  providers can be configured without a GPU.
- Media servers such as Jellyfin, Emby, Plex, and Audiobookshelf can be
  connected to the media surfaces.
- The cast feature sends a chat, avatar, audio, video, comic, or game to a TV.
  The optional Android TV receiver is in `augmentum/cast/android-tv-receiver/`.
- The game agent can play supported emulators by looking at the screen. Game
  streaming is an optional Compose overlay.
- Connect provides WebRTC calls and encrypted text threads between instances
  and contacts.
- Fabric lets paired instances share capabilities such as model inference,
  image generation, speech, knowledge search, code execution, and cast
  rendering. Fabric is off by default.

### Discover

The Discover panel installs optional services through Docker Compose. The
curated catalog currently contains 43 listings, grouped into categories such as
Providers, Add-ons, Files and Productivity, Media, Networking, Automation, and
Developer Tools. Examples include Jellyfin, Suwayomi, and a vLLM model-swap
server.

Installed services are placed behind the same HTTPS gateway. Media servers can
be connected to the media surfaces. Discover also accepts custom stores.

## Management

From a clone, `start.sh` reads `.augmentum.conf` and runs Docker Compose with
the selected overlays.

```bash
./start.sh -d       # start in the background
./start.sh logs     # show logs
./start.sh logs -f  # follow logs
./start.sh ps       # show running services
./start.sh restart  # restart services
./start.sh down     # stop services
./start.sh build    # rebuild the local image
```

`setup.sh` can be run again to change the CPU/GPU choice or optional services.
It preserves the existing configuration.

The checkout also contains `./augmentum-cli`, a small management wrapper. It
supports `up`, `down`, `restart`, `status`, `logs`, `update`, `add`, `remove`,
and `doctor`. `add` and `remove` accept `images`, `browser`, `ocr`, `games`,
`classifier`, and `dev`.

### Optional Compose overlays

The base stack starts Augmentum, Caddy, SearXNG, the sandboxed executor, the
Docker socket proxy, and the container health supervisor. Optional features are
added with overlay files.

| Overlay | Adds |
| --- | --- |
| `compose.gpu.yaml` | NVIDIA GPU access and local image generation |
| `compose.classifier.yaml` | Classifier sidecar used by the setup wizard |
| `compose.kokoro.yaml` | Kokoro TTS sidecar |
| `compose.qwen-tts.yaml` | Qwen3 TTS |
| `compose.chatterbox.yaml` | Chatterbox voice cloning |
| `compose.chatterbox-turbo.yaml` | Chatterbox Turbo |
| `compose.fish-tts.yaml` | Fish Speech |
| `compose.sesame-csm.yaml` | Sesame CSM companion voice |
| `compose.speaches.yaml` | Multilingual speech-to-text with faster-whisper |
| `compose.game-stream.yaml` | Game streaming |
| `compose.browser.yaml` | Browser sidecar for coder |
| `compose.calling.yaml` | LiveKit and TURN services for Connect calls |
| `compose.ocr.yaml` | OCR service |
| `compose.vllm.yaml` | vLLM and llama-swap backend |

This is not the full overlay list. `setup.sh` shows the services it manages.

Run an overlay by adding it to the Compose file list:

```bash
docker compose -f compose.yaml -f compose.gpu.yaml up -d
```

The setup wizard writes the selected overlays to `.augmentum.conf`, and
`start.sh` reads that file.

### Data and backups

Application state lives in Docker named volumes. A few small directories are
bind-mounted from the checkout: `./config` (read-only), `./config/searxng`,
`./data/voices`, `./data/marketplace`, `./poses`, and `./services/game-stream`.
A pull-only install needs the SearXNG settings file in
`./config/searxng/settings.yml` before the first start. The one-line installer
fetches it.

The SQLite database and its backups are under `/data` inside the container. The
backup job writes to `/data/backups` with restricted permissions. If you
bind-mount `/data` to a host directory, restrict that directory yourself.

### Updates

For a source checkout:

```bash
git pull
./start.sh build
```

`start.sh build` is needed when dependencies, the Dockerfiles, or the bundled
`llama-server` version change. A plain restart is enough for source-only
changes.

The repository also contains `scripts/update.sh`, which pulls the configured
remote and restarts a node, and `scripts/deploy-nodes.sh`, which updates a list
of configured nodes. These scripts are for multi-machine setups and expect git
access between the machines.

## APIs

Augmentum exposes three protocol families on port 6100. All `/v1` endpoints
require an Augmentum API key. Setup and login use the native `/api` routes.

| Protocol | Endpoints |
| --- | --- |
| Ollama | `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/ps`, `/api/embed`, `/api/embeddings` |
| OpenAI | `/v1/chat/completions`, `/v1/models`, `/v1/embeddings`, `/v1/images/generations`, `/v1/images/edits`, `/v1/audio/speech`, `/v1/audio/transcriptions` |
| Anthropic | `/v1/messages`, `/v1/messages/count_tokens` |
| Tools | `/v1/tools` |

The OpenAI surface supports streaming and non-streaming chat. There is no
legacy `/v1/completions` endpoint; use `/v1/chat/completions`.

API keys are created in the web interface and use the `sk-aug-` prefix. Send a
key as `Authorization: Bearer sk-aug-...` or `x-api-key: sk-aug-...`.

Set the mode with `X-Augmentum-Mode: direct`, `passthrough`, `analytical`,
`narrative`, `agentic`, or `coder`, or with the matching model prefix. The
header wins when both are present. The full API reference is in
[`docs/external-api.md`](docs/external-api.md).

## Configuration

Most operational settings are changed in the web interface. Deployment values
are read from environment variables with the `AUGMENTUM_` prefix, normally from
`.env`.

| Variable | Default | Purpose |
| --- | --- | --- |
| `AUGMENTUM_PORT` | `6100` | HTTP and API port |
| `AUGMENTUM_BIND_HOST` | `127.0.0.1` | Host interface for published ports |
| `AUGMENTUM_DATA_DIR` | `/data` in Docker | Database, models, and generated files |
| `AUGMENTUM_LOG_LEVEL` | `INFO` | Log level |
| `AUGMENTUM_DEFAULT_BACKEND` | `engine` | `engine`, `openai`, or `ollama` |
| `AUGMENTUM_OPENAI_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible backend URL |
| `AUGMENTUM_OLLAMA_BASE_URL` | empty | External Ollama URL |
| `AUGMENTUM_DEFAULT_NUM_CTX` | `8192` | Default context window |

Model management, voice, companion behavior, image generation, knowledge packs,
and most feature settings are in the Settings panel.

## Architecture

The server is a FastAPI application backed by SQLite through aiosqlite. It has
four main layers:

1. The HTTP and WebSocket surface. Route modules are under
   `augmentum/proxy/`; the main application is `augmentum/proxy/server.py`.
2. The request classifier and mode handlers. The classifier is
   `augmentum/classifier/router.py`; the modes are under `augmentum/modes/`.
3. The model layer. `augmentum/models/llama_server_manager.py` manages three
   `llama-server` slots: the primary chat model, an idle utility model, and a
   resident classifier and vision model. A provider registry routes requests to
   local, cloud, Ollama, or Fabric backends.
4. The data layer. `augmentum/state/` owns the schema, migrations, settings
   store, and backups.

A request can be handled by the application directly, forwarded to a local
model, forwarded to an external provider, or routed to a paired Fabric peer.
The response streams back through the same HTTP or WebSocket connection.

Code execution runs in a separate executor container. Coder work runs in a
separate workspace container. The Augmentum container reaches Docker through a
socket proxy with a restricted endpoint list; it does not mount the Docker
socket directly.

The database has 203 user-scoped tables. Every user-owned table has a
`user_id` column, and store functions take a `user_id` argument. The
authentication middleware attaches the current user to the request, and route
handlers pass that value to the store layer.

## Security

- The default install binds to `127.0.0.1`. Set `AUGMENTUM_BIND_HOST=0.0.0.0`
  only when you intend to expose the service to other devices.
- Passwords are hashed with Argon2id. Sessions use opaque tokens. The auth
  middleware fails closed when a request is not authenticated.
- Data is scoped by `user_id` in the route and storage layers.
- The Python executor container runs read-only, drops Linux capabilities, has
  no network access, and is limited to 1 GB of memory and 64 processes. Each
  Python subprocess is limited to 256 MB and 10 processes.
- The Docker socket is exposed only to the socket proxy. The proxy allows the
  endpoints needed for containers, images, volumes, networks, exec, info, and
  build; other endpoints are denied.
- The default install has no telemetry, analytics, or phone-home behavior.
  Data leaves the machine only when you configure a cloud provider or use a
  service that requires the network.
- HTTPS is served by Caddy on port 6443 with a local certificate authority.
  Plain HTTP stays on port 6100.

The full threat model and reporting process are in [`SECURITY.md`](SECURITY.md).
The contributor-facing security patterns are in
[`docs/security_model.md`](docs/security_model.md).

## Development

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest tests/
ruff check augmentum/ tests/
```

The test suite includes unit tests, JavaScript tests, and live tests that need a
running server or external services. Live tests are skipped or marked when
their dependencies are absent. The project is a beta and the suite is not a
complete substitute for testing your own deployment.

The repository layout is described in [`AGENTS.md`](AGENTS.md) and
[`CLAUDE.md`](CLAUDE.md). The main directories are:

- `augmentum/`: server code.
- `ui/`: web interface.
- `config/`: SearXNG and application configuration.
- `executor/`: sandboxed Python executor.
- `services/`: optional service containers.
- `tests/`: Python and JavaScript tests.
- `docs/`: user and contributor documentation.

## Documentation

Start with [`docs/README.md`](docs/README.md).

- [Modes](docs/modes.md)
- [Coder](docs/coder.md)
- [Companion](docs/companion.md)
- [Voice and wake word](docs/voice.md)
- [Narrative](docs/narrative.md)
- [Image generation](docs/image.md)
- [Discover](docs/discover.md)
- [Powers](docs/powers.md)
- [Model Manager](docs/model-manager.md)
- [The engine](docs/engine.md)
- [Fabric](docs/fabric.md)
- [Connect](docs/connect.md)
- [External API](docs/external-api.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Security model](docs/security_model.md)
- [Privacy](docs/PRIVACY.md)

## Project status

Augmentum is a beta. It is developed and tested by one person and has not had
an external security audit. Some features are opt-in and less mature than the
core chat and API paths. Test the install and the features you depend on before
using it for important data.

## License

AGPL-3.0-or-later. See [LICENSE](LICENSE).
