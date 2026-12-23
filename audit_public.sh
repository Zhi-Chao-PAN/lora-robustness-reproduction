#!/bin/sh
# Audit the archived records from the checkout that contains this script.
set -eu
cd "$(dirname "$0")"

if command -v sha256sum >/dev/null 2>&1; then
    sha256sum --strict -c SHA256SUMS
else
    shasum -a 256 --strict -c SHA256SUMS
fi

for audit in verify_public_bundle.py verify_public_source_replay.py verify_public_upstream_replay.py; do
    printf '\nRunning %s\n' "$audit"
    python3 "$audit"
done
printf '\nPublic archive audit passed.\n'
