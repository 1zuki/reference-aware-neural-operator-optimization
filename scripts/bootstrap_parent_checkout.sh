#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="$ROOT/tsunami-surrogate"
REMOTE="https://github.com/1zuki/tsunami-surrogate.git"
COMMIT="${PARENT_CHECKOUT_COMMIT:-fe862751f26d4eeb918e7922c75ddab3831a9b44}"

if [[ ! -d "$TARGET/.git" ]]; then
  git clone "$REMOTE" "$TARGET"
fi

if ! git -C "$TARGET" cat-file -e "$COMMIT^{commit}" 2>/dev/null; then
  LOCAL_PARENT="$ROOT/../tsunami-surrogate"
  if [[ -d "$LOCAL_PARENT/.git" ]]; then
    git -C "$TARGET" fetch --quiet "$LOCAL_PARENT" main
  else
    git -C "$TARGET" fetch --quiet origin
  fi
fi
CURRENT="$(git -C "$TARGET" rev-parse HEAD 2>/dev/null || true)"
if [[ "$CURRENT" != "$COMMIT" ]]; then
  if [[ -n "$(git -C "$TARGET" status --short)" ]]; then
    printf 'Refusing to switch a dirty parent checkout: %s\n' "$TARGET" >&2
    exit 1
  fi
  git -C "$TARGET" checkout --detach "$COMMIT"
fi

if [[ ! -e "$TARGET/tsunami_surrogate" ]]; then
  ln -s "$TARGET/src" "$TARGET/tsunami_surrogate"
fi

for directory in data experiments; do
  external="$ROOT/../tsunami-surrogate/$directory"
  nested="$TARGET/$directory"
  if [[ ! -e "$nested" && -e "$external" ]]; then
    ln -s "$external" "$nested"
  fi
done

for directory in data experiments; do
  grep -qxF "$directory" "$TARGET/.git/info/exclude" 2>/dev/null || \
    printf '%s\n' "$directory" >> "$TARGET/.git/info/exclude"
done
grep -qxF "tsunami_surrogate" "$TARGET/.git/info/exclude" 2>/dev/null || \
  printf '%s\n' "tsunami_surrogate" >> "$TARGET/.git/info/exclude"

git -C "$TARGET" config --local advice.detachedHead false
printf 'Parent checkout ready at %s (%s)\n' "$TARGET" "$(git -C "$TARGET" rev-parse HEAD)"
