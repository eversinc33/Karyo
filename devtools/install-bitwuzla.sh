#!/usr/bin/env bash
# Builds Bitwuzla as a shared library and installs it with its pkg-config file.
# Needs git, meson, ninja, libgmp-dev and libmpfr-dev.
# Usage: install-bitwuzla.sh [prefix]   (default /usr/local)
set -euo pipefail
version=0.9.1
prefix=${1:-/usr/local}
src=$(mktemp -d)
trap 'rm -rf "$src"' EXIT
git clone --quiet --depth 1 --branch "$version" https://github.com/bitwuzla/bitwuzla "$src"
meson setup "$src/build" "$src" --buildtype release -Ddefault_library=shared -Dtesting=disabled \
  --prefix "$prefix" --libdir lib
ninja -C "$src/build" install
if [ "$(id -u)" -eq 0 ] && command -v ldconfig >/dev/null 2>&1; then
  ldconfig
fi
