#!/usr/bin/env bash
# Resolve a release's tag in a full-history checkout, peeling annotated tags.
# Never fall back to a similarly named branch or to target_commitish.
release_tag_commit() {
  local ref="refs/tags/$1"
  git check-ref-format "$ref" >/dev/null &&
    git rev-parse --verify --quiet "$ref^{commit}"
}
