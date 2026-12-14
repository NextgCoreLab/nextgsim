#!/usr/bin/env bash
# #618: build the mdBook in docs-book/ into docs/book/ and check the result.
# pages.yml runs this before it uploads docs/, and the CI Book job runs it on
# every push and PR, so the book that is deployed and the book that is gated
# pass the same checks. Run it from the repository root, with mdBook on PATH
# (both workflows install 0.5.4).
#
#   scripts/check_book.sh               build docs-book/ and check it
#   scripts/check_book.sh --self-test   run the checks on a throwaway book,
#                                       clean and with each fault planted
#
# It fails when:
# - `mdbook build` fails. A SUMMARY.md entry whose file is missing fails it,
#   because book.toml sets create-missing = false;
# - mdBook logs an ERROR line. It exits 0 after some errors: an {{#include}}
#   of a missing file leaves the directive's text in the page;
# - no docs/book/index.html was written (book.toml's build-dir moved);
# - a tracked page under docs-book/src/ has no built .html. mdBook builds only
#   the pages SUMMARY.md lists, and leaves out any other page without a word;
# - there is no tracked page under docs-book/src/ at all, so the check above
#   would pass on nothing (book.toml's src moved, say).
set -euo pipefail

check() {
  local log pages=0 missing=0 md rel html
  log=$(mktemp "${TMPDIR:-/tmp}/check_book.XXXXXX")
  # mdBook's output stays in the job log (tee) and in $log for the ERROR check.
  if ! mdbook build docs-book 2>&1 | tee "$log"; then
    rm -f "$log"
    echo "::error::mdbook build docs-book failed (output above)"
    return 1
  fi
  if grep -qE '^[[:space:]]*ERROR[[:space:]]' "$log"; then
    rm -f "$log"
    echo "::error::mdbook logged an ERROR (above) but exited 0; the book would ship with it"
    return 1
  fi
  rm -f "$log"
  if [[ ! -f docs/book/index.html ]]; then
    echo "::error::mdbook wrote no docs/book/index.html; check build-dir in docs-book/book.toml"
    return 1
  fi
  # -z: NUL-separated and unquoted, so a non-ASCII name arrives as it is.
  while IFS= read -r -d '' md; do
    rel=${md#docs-book/src/}
    if [[ "$rel" == SUMMARY.md ]]; then continue; fi
    pages=$((pages + 1))
    case "$rel" in
      README.md | */README.md) html=${rel%README.md}index.html ;;
      *) html=${rel%.md}.html ;;
    esac
    if [[ ! -f "docs/book/$html" ]]; then
      echo "::error file=$md::$md is not in docs-book/src/SUMMARY.md, so the book leaves it out"
      missing=1
    fi
  done < <(git ls-files -z -- 'docs-book/src/*.md')
  if [[ "$pages" -eq 0 ]]; then
    echo "::error::no tracked page under docs-book/src/; the page check would pass on nothing"
    return 1
  fi
  if [[ "$missing" -ne 0 ]]; then return 1; fi
  echo "check_book: built docs/book; all $pages pages under docs-book/src/ are in it"
}

# A minimal book laid out like this repository's, in a new git repo at $1.
make_book() {
  mkdir -p "$1/docs-book/src/demos"
  cat > "$1/docs-book/book.toml" <<'EOF'
[book]
title = "check_book self-test"
src = "src"

[build]
build-dir = "../docs/book"
create-missing = false
EOF
  printf '# Summary\n\n- [One](one.md)\n- [Café](demos/café.md)\n' > "$1/docs-book/src/SUMMARY.md"
  printf '# One\n' > "$1/docs-book/src/one.md"
  printf '# Café\n' > "$1/docs-book/src/demos/café.md"
  git -c init.defaultBranch=main -C "$1" init -q
  git -C "$1" add -A
}

# Replace one line of book.toml in the book at $1 ($2: old line, $3: new line).
set_toml() {
  local f="$1/docs-book/book.toml" line out=""
  while IFS= read -r line; do
    if [[ "$line" == "$2" ]]; then line=$3; fi
    out+="$line"$'\n'
  done < "$f"
  printf '%s' "$out" > "$f"
}

self_test() {
  local bad=0 i=0 want expect what got dir
  # Global, not local: the EXIT trap runs after this function has returned.
  selftest_tmp=$(mktemp -d "${TMPDIR:-/tmp}/check_book_selftest.XXXXXX")
  trap 'rm -rf "$selftest_tmp"' EXIT
  # Each case: the expected result and a line its output must hold, then a
  # fresh book with one planted fault.
  while IFS='|' read -r want expect what; do
    i=$((i + 1)); dir="$selftest_tmp/$i"
    make_book "$dir"
    case "$i" in
      1) ;;
      2) printf '# Extra\n' > "$dir/docs-book/src/extra.md"; git -C "$dir" add -A ;;
      3) printf '# Naive\n' > "$dir/docs-book/src/demos/naïve.md"; git -C "$dir" add -A ;;
      4) printf '\n{{#include does-not-exist.md}}\n' >> "$dir/docs-book/src/one.md" ;;
      5) printf -- '- [Gone](gone.md)\n' >> "$dir/docs-book/src/SUMMARY.md" ;;
      6) git -C "$dir" mv docs-book/src docs-book/pages
         set_toml "$dir" 'src = "src"' 'src = "pages"' ;;
      7) set_toml "$dir" 'build-dir = "../docs/book"' 'build-dir = "../docs/elsewhere"' ;;
    esac
    if (cd "$dir" && check) > "$dir.log" 2>&1; then got=pass; else got=fail; fi
    if [[ "$got" == "$want" ]] && grep -qF -- "$expect" "$dir.log"; then
      echo "self-test ok ($want): $what"
    else
      echo "self-test WRONG (expected $want with \"$expect\", got $got): $what"
      sed 's/^/    | /' "$dir.log"
      bad=1
    fi
  done <<'CASES'
pass|all 2 pages under docs-book/src/ are in it|a clean book, with a listed page whose name is not ASCII
fail|::docs-book/src/extra.md is not in|a tracked page that SUMMARY.md does not list
fail|::docs-book/src/demos/naïve.md is not in|a tracked page whose name is not ASCII, not listed in SUMMARY.md
fail|mdbook logged an ERROR|an {{#include}} of a missing file (mdBook logs an ERROR and exits 0)
fail|mdbook build docs-book failed|a SUMMARY.md entry whose file is missing
fail|no tracked page under docs-book/src/|book.toml's src moved, so no page is under docs-book/src/
fail|mdbook wrote no docs/book/index.html|book.toml's build-dir moved, so there is no docs/book/index.html
CASES
  if [[ "$i" -ne 7 ]]; then echo "self-test: ran $i cases, expected 7"; bad=1; fi
  return "$bad"
}

case "${1:-}" in
  "") check ;;
  --self-test) self_test ;;
  *) echo "usage: $0 [--self-test]" >&2; exit 2 ;;
esac
