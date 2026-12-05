# Augmentum documentation

These pages explain how to install, use, and extend Augmentum. The
[project README](../README.md) covers installation and the main features. The
pages here go deeper on individual areas.

If you are using an AI coding agent, point it at [`AGENTS.md`](../AGENTS.md) or
[`CLAUDE.md`](../CLAUDE.md). Those files describe the repository layout,
development commands, and coding conventions.

## Install and configure

- [Install and setup](../README.md#install): setup wizard, pull-only installer,
  and manual Docker Compose installation.
- [Configuration](../README.md#configuration): environment variables and the
  Settings panel.
- [Model Manager](model-manager.md): model download, GPU layers, context size,
  KV-cache settings, expert offload, and model roles.

## Use Augmentum

- [Modes](modes.md): the five classifier-routed modes, the explicit direct
  mode, model prefixes, and the `X-Augmentum-Mode` header.
- [Coder](coder.md): the containerized coding agent, workspace profiles, tools,
  permissions, browser control, preview, and sub-agents.
- [Companion](companion.md): the optional autonomous companion, its settings,
  and its safety limits. It is off by default.
- [Voice and wake word](voice.md): speech input, speech output, the voice
  pipeline, and personal wake-word training.
- [Narrative](narrative.md): character cards, lorebooks, world state, and
  long-form story sessions.
- [Image generation](image.md): local and cloud image generation, image edits,
  inpainting, and upscaling.
- [Discover](discover.md): installing optional services through the Discover
  panel, the service catalog, and custom stores.
- [Powers](powers.md): reusable capability packs that shape coder runs.
- [Knowledge packs](../README.md#knowledge-packs): offline ZIM and augpack
  collections for grounded answers.

## Network and devices

- [Fabric](fabric.md): pairing Augmentum instances and sharing capabilities
  across machines.
- [Connect](connect.md): calls, encrypted text threads, contacts, guest access,
  and reachability planning.
- [Connect federation](connect-federation.md): identity, federation, and the
  trust model between instances.
- [External MCP servers](connect-external-mcp-servers.md): adding outside MCP
  tools to chat and coder.
- [Use Augmentum from Claude](connect-to-claude-mcp.md): using Augmentum as an
  MCP server from Claude Desktop or another MCP client.
- [Cast to Android TV](cast-android-tv.md): building and sideloading the
  optional Android TV receiver.
- [Web Push setup](web-push-setup.md): push notifications when the browser tab
  is closed.

## Reference

- [External API](external-api.md): the OpenAI, Ollama, and Anthropic-compatible
  endpoints, authentication, request modes, and `/v1/tools`.
- [Architecture](ARCHITECTURE.md): request flow, modes, model slots, storage,
  and the main subsystems.
- [Subsystems](subsystems.md): a deeper reference for each subsystem.
- [Model settings map](model-setting-map.md): where model settings are stored
  and which layer applies them.
- [Provider integration matrix](provider-integration-matrix.md): provider
  capabilities and known gaps.
- [Testing](testing.md): test rules and local test commands.

## Security and privacy

- [Security model](security_model.md): the contributor-facing threat model and
  the security patterns used in the code.
- [Privacy](PRIVACY.md): what stays local, what can leave the machine, and which
  settings control outbound traffic.
- [macOS hardening](MAC_HARDENING.md): host-side hardening notes for macOS.
