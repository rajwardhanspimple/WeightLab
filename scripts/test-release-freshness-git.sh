#!/usr/bin/env bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/release-freshness-git.sh"
sandbox="$(mktemp -d)"
trap 'rm -rf -- "$sandbox"' EXIT
git init -q --initial-branch=main "$sandbox"
cd "$sandbox"
git config user.name 'Release freshness test'
git config user.email 'release-test@example.invalid'
git config commit.gpgsign false
git config tag.gpgSign false
git commit -q --allow-empty -m 'Released revision'
old="$(git rev-parse HEAD)"
git tag old-lightweight
git tag -a old-annotated -m 'Old release'
git commit -q --allow-empty -m 'Later merged PR'
merged="$(git rev-parse HEAD)"
git tag current-lightweight
git tag -a current-annotated -m 'Current release'
git commit -q --allow-empty -m 'Later revision'
git tag descendant

# An existing tag can be older than main even when target_commitish names main.
[[ "$(git rev-parse main)" != "$old" ]]
git merge-base --is-ancestor "$merged" main
for tag in old-lightweight old-annotated; do
  resolved="$(release_tag_commit "$tag")"
  [[ "$resolved" == "$old" ]]
  if git merge-base --is-ancestor "$merged" "$resolved"; then
    echo "Stale release $tag was incorrectly treated as fresh" >&2
    exit 1
  else
    [[ "$?" == 1 ]]
  fi
done
for tag in current-lightweight current-annotated descendant; do
  resolved="$(release_tag_commit "$tag")"
  git merge-base --is-ancestor "$merged" "$resolved"
done
# A branch named main must not be accepted as a tag; invalid tags also fail.
for tag in main missing 'bad..tag'; do
  if release_tag_commit "$tag"; then
    echo "Nonexistent or invalid tag $tag resolved unexpectedly" >&2
    exit 1
  fi
done
echo 'Release freshness: offline tag ancestry checks passed.'
