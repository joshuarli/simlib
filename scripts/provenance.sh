#!/usr/bin/env bash
# Checks that every file under fixtures/ carries an explicit source and
# license classification in fixtures/PROVENANCE.tsv, that its recorded SHA-256
# matches the bytes on disk, and that fixture content names no private donor.
set -euo pipefail
cd "$(dirname "$0")/.."

manifest="fixtures/PROVENANCE.tsv"
status=0

fail() {
  echo "provenance: $*" >&2
  status=1
}

if [[ ! -f "$manifest" ]]; then
  echo "provenance: missing $manifest" >&2
  exit 1
fi

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    echo "provenance: need sha256sum or shasum on PATH" >&2
    exit 1
  fi
}

listed_tmp=$(mktemp)
disk_tmp=$(mktemp)
trap 'rm -f "$listed_tmp" "$disk_tmp"' EXIT

rows=0
while IFS=$'\t' read -r path source_class origin license digest; do
  [[ -z "$path" || "$path" == \#* ]] && continue
  if [[ "$path" == "path" && "$source_class" == "source_class" ]]; then
    continue
  fi
  rows=$((rows + 1))
  case "$source_class" in
    synthetic-independently-authored | public-specification) ;;
    *) fail "unclassified source class '$source_class' for $path" ;;
  esac
  [[ -n "$origin" ]] || fail "missing origin classification for $path"
  [[ -n "$license" ]] || fail "missing license classification for $path"
  if [[ ! -f "$path" ]]; then
    fail "manifest lists missing file: $path"
    continue
  fi
  echo "$path" >>"$listed_tmp"
  actual=$(sha256_file "$path")
  if [[ "$actual" != "$digest" ]]; then
    fail "digest mismatch for $path: manifest $digest, actual $actual"
  fi
done <"$manifest"

duplicates=$(LC_ALL=C sort "$listed_tmp" | uniq -d)
if [[ -n "$duplicates" ]]; then
  fail "duplicate manifest rows: $duplicates"
fi

find fixtures -type f ! -path "$manifest" | LC_ALL=C sort >"$disk_tmp"
unclassified=$(LC_ALL=C comm -23 "$disk_tmp" <(LC_ALL=C sort -u "$listed_tmp"))
if [[ -n "$unclassified" ]]; then
  fail "unclassified fixture files: $unclassified"
fi

if grep -rIqE '\b(tornlab|ck3lab|aincrad2?|sc4|porygon)\b' fixtures/; then
  fail "fixture content references a private donor identifier"
fi

if [[ $status -ne 0 ]]; then
  echo "provenance: FAILED" >&2
  exit 1
fi
echo "provenance: ok ($rows classified files)"
