#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="$ROOT/tsunami-surrogate"
REMOTE="https://github.com/1zuki/tsunami-surrogate.git"
COMMIT="23864a006d0655192f9e878537502b7cb778c612"

if [[ ! -d "$TARGET/.git" ]]; then
  git clone "$REMOTE" "$TARGET"
fi

git -C "$TARGET" fetch --quiet origin
CURRENT="$(git -C "$TARGET" rev-parse HEAD 2>/dev/null || true)"
if [[ "$CURRENT" != "$COMMIT" ]]; then
  if [[ -n "$(git -C "$TARGET" status --short)" ]]; then
    printf 'Refusing to switch a dirty parent checkout: %s\n' "$TARGET" >&2
    exit 1
  fi
  git -C "$TARGET" checkout --detach "$COMMIT"
fi

"$ROOT/scripts/prepare_parent_namespace.sh"

if [[ ! -e "$TARGET/tsunami_surrogate" ]]; then
  ln -s "$ROOT/tsunami_surrogate" "$TARGET/tsunami_surrogate"
fi

for directory in data experiments; do
  external="$ROOT/../tsunami-surrogate/$directory"
  nested="$TARGET/$directory"
  if [[ ! -e "$nested" && -e "$external" ]]; then
    ln -s "$external" "$nested"
  fi
done

for directory in data experiments; do
  grep -qxF "$directory/" "$TARGET/.git/info/exclude" 2>/dev/null || \
    printf '%s\n' "$directory/" >> "$TARGET/.git/info/exclude"
done

git -C "$TARGET" config --local advice.detachedHead false
printf 'Parent checkout ready at %s (%s)\n' "$TARGET" "$(git -C "$TARGET" rev-parse HEAD)"
