#!/usr/bin/env bash
# Adds the committed plugin/ to a Stash plugin source: <outdir>/index.yml plus
# one zip per version. A version that was already published is never replaced,
# so plugin changes only reach users once PLUGIN_VERSION is bumped.
#
# Usage: ./scripts/build-plugin-index.sh <outdir>
set -euo pipefail

# Stash names the install folder after this id; it must match PLUGIN_ID in stash-sense-core.js
ID=stash-sense2
OUT="$(mkdir -p "$1" && cd "$1" && pwd)"
cd "$(dirname "$0")/.."

field() { git show HEAD:plugin/stash-sense.yml | sed -n "s/^$1: //p" | head -1; }
version="$(field version)"
zip="$ID-$version.zip"
if [[ -e "$OUT/$zip" ]]; then
  echo "$version is already published"
  exit 0
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
git archive HEAD:plugin | tar -x -C "$tmp"
mv "$tmp/stash-sense.yml" "$tmp/$ID.yml"
(cd "$tmp" && zip -qr "$OUT/$zip" .)

cat > "$OUT/index.yml" <<EOF
- id: $ID
  name: $(field name)
  version: "$version"
  date: "$(TZ=UTC0 git log -1 --date='format-local:%F %T' --format=%cd)"
  path: $zip
  sha256: $(sha256sum "$OUT/$zip" | cut -d' ' -f1)
  requires: []
  metadata:
    description: $(field description)
EOF
echo "Added $version"
