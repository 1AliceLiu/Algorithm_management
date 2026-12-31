#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p runtime
tmp=$(mktemp runtime/scan.XXXXXX)
trap 'rm -f "$tmp"' EXIT
runuser -u nobody -- python3 -I -B tools/scan.py > "$tmp"
chmod 644 "$tmp"
mv "$tmp" runtime/projects.json
