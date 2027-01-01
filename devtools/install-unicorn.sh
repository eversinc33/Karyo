#!/usr/bin/env bash
# Installs Unicorn 2.1.4 prebuilt shared library and headers into [prefix] (default /usr/local).
# Needs curl, sha256sum, and 7z (p7zip-full).
# Usage: install-unicorn.sh [prefix]   (default /usr/local)
set -euo pipefail
version=2.1.4
sha256=07841e2df55a6d4ac063017bdfd861f1712083c6f2ffe5fe96973c834cd772dc
prefix=${1:-/usr/local}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
curl -fsSL "https://github.com/unicorn-engine/unicorn/releases/download/${version}/ubuntu-cmake-shared-x64.7z" \
  -o "$tmp/unicorn.7z"
echo "${sha256}  $tmp/unicorn.7z" | sha256sum -c -
7z x "$tmp/unicorn.7z" -o"$tmp/extracted" 'include/*' 'lib/*' -y >/dev/null
mkdir -p "$prefix/include" "$prefix/lib"
cp -a "$tmp/extracted/include/." "$prefix/include/"
cp -a "$tmp/extracted/lib/libunicorn.so"* "$prefix/lib/"
if [ "$(id -u)" -eq 0 ] && command -v ldconfig >/dev/null 2>&1; then
  ldconfig
fi
