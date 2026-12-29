#!/usr/bin/env bash
# Extract only test data into a new directory. No historical code runs.
set -euo pipefail
test "$#" -eq 1 || { echo "Usage: $0 NEW_DIRECTORY" >&2; exit 2; }
tree=33530f185f80a80d6980f55b48e0b59c0b004e12:studio-native/tests/fixtures/checkpoint-format
test "$(git rev-parse "$tree")" = 19fcc53b6e73b2e234b84e0046deddbdde7ca8bb
mkdir "$1"
git -c core.autocrlf=false archive "$tree" -- '*.safetensors' '*.moex' '*.json' '*.jsonl' | tar -xf - -C "$1"
test -s "$1/small.safetensors"
