# Discover

The Discover panel installs optional services as Docker containers and places
them behind the same HTTPS gateway as Augmentum. The curated catalog currently
contains 43 listings.

## Service categories

The catalog is grouped into categories such as:

- Providers: extra model and inference backends, such as a vLLM model-swap
  server.
- Add-ons: Augmentum-specific extensions.
- Files and Productivity: document, note, and file tools.
- Media: Jellyfin, Emby, Audiobookshelf, and other media servers.
- Networking: proxies and network utilities.
- Automation: schedulers and automation platforms.
- Developer Tools: development and operations services.

The exact set changes over time. The catalog is not the same as the list of
optional Compose overlays in the setup wizard; Discover installs containers
after Augmentum is running.

## Install a service

1. Open Discover and select a service.
2. Select Install. Augmentum pulls the image and starts the container.
3. The service is published through Caddy with the local HTTPS certificate.
   Where supported, it is also announced by mDNS on the local network.
4. Set a memory limit for the service if needed. Use Update in the same panel
   to pull a newer image.

Some services are connected to an Augmentum feature after installation. A media
server appears in the media surfaces. A vLLM-swap backend appears as a model
provider. Others are only hosted behind the gateway.

## Why use the gateway

- One HTTPS origin and one certificate authority for the hosted services.
- One place to install, update, and set memory limits.
- mDNS discovery where the service supports it.
- Access from a phone, TV, or another device on the same network without
  opening a separate port for each application.

## Custom stores

Discover can read additional listing stores. You can add a store in the panel,
sync it, and install services from it. The built-in catalog is curated; custom
stores are not reviewed by the project.

## Media servers

Jellyfin, Emby, Plex, and Audiobookshelf can be connected to the media
surfaces. The Discover installer handles first-run setup for some services and
stores their credentials for the current user. Library queries go only to the
server you configure.
