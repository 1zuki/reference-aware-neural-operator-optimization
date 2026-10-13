#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="$ROOT/tsunami-surrogate"

if [[ ! -d "$TARGET/src" ]]; then
  printf 'Missing parent source checkout: %s\n' "$TARGET" >&2
  exit 1
fi

while IFS= read -r -d '' file; do
  sed -i -E \
    -e 's/^(from|import)[[:space:]]+src\./\1 tsunami_surrogate./' \
    -e 's/^([[:space:]]+)(from|import)[[:space:]]+src\./\1\2 tsunami_surrogate./' \
    "$file"
done < <(find "$TARGET/src" "$TARGET/scripts" -type f -name '*.py' -print0)

printf 'Prepared parent imports under %s\n' "$TARGET"
