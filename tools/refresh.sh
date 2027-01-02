#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p runtime
tmp=$(mktemp runtime/scan.XXXXXX)
trap 'rm -f "$tmp"' EXIT
if [ "${1:-}" = "--imports" ]; then
    install -d -m 700 -o nobody -g nogroup runtime/figures
    # Hold the exclusive lock until the full snapshot has been published.
    exec 9<runtime/figures
    flock -x 9
    runuser -u nobody -- python3 -I -B tools/collect.py > "$tmp"
    chown root:nogroup "$tmp"
    chmod 640 "$tmp"
    mv "$tmp" runtime/imports.json
    exit
fi
runuser -u nobody -- python3 -I -B tools/scan.py > "$tmp"
chmod 644 "$tmp"
mv "$tmp" runtime/projects.json
