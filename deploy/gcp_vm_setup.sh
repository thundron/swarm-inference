#!/usr/bin/env bash
# Startup script for GCP multi-region WAN benchmark nodes (Debian 12 x86_64).
# Installs apt packages (gcc, make, patch, unzip, xz), Node 22, and the base /opt/wan layout.
# The Freedoom WAD and doomgeneric source are NOT fetched here: engine/build.sh fetches
# SHA-256-verified Freedoom 0.12.1 and the pinned doomgeneric revision at build time.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

mkdir -p /opt/wan
if [ -f /opt/wan/.base_ready ]; then
  exit 0
fi

apt-get update -qq
apt-get install -y -qq curl ca-certificates gcc make patch unzip xz-utils python3 >/dev/null

# Install Node 22 binary directly (faster and leaner than distro packages)
if ! command -v node >/dev/null 2>&1; then
  NODE_VER="v22.14.0"
  curl -fsSL "https://nodejs.org/dist/${NODE_VER}/node-${NODE_VER}-linux-x64.tar.xz" -o /tmp/node.tar.xz
  tar -xJf /tmp/node.tar.xz -C /usr/local --strip-components=1
  rm -f /tmp/node.tar.xz
fi

chmod -R a+rX /opt/wan
touch /opt/wan/.base_ready
