#!/usr/bin/env bash
# Ship the same pinned Qwen slice as the browser, never the regression inputs.
copy_bundle_data() {
  local sample="$1" dest="$2" self="$3" f
  local name=Qwen2.5-0.5B-excerpt.safetensors
  local digest=8c519da1911b3cac80a29373b59ec2122fc98196cf404853843c44cd808e9067
  mkdir -p "$dest/examples" "$dest/docs"
  test -f "$sample" && ! test -L "$sample" || return 1
  cp "$sample" "$dest/examples/$name"
  printf '%s  examples/%s\n' "$digest" "$name" > "$dest/EXAMPLE-SHA256SUMS.txt"
  (cd "$dest" && sha256sum -c EXAMPLE-SHA256SUMS.txt) || return 1
  for f in LICENSE NOTICE LICENSING.md; do
    test -f "$self/../$f" && ! test -L "$self/../$f" || { echo "Missing or linked project notice: $f" >&2; return 1; }
    cp "$self/../$f" "$dest/$f" || return 1
  done
  cp "$self/README.md" "$dest/README.md"
  # Explicit text-only allowlist, shared by the Linux and Windows packagers.
  # Never recursively include a checkpoint, fixture capture or private workspace.
  while IFS= read -r f || [[ -n $f ]]; do
    f=${f%$'\r'} # Normalize CRLF from Git for Windows before enforcing the allowlist.
    [[ $f =~ ^([A-Z0-9-]+[.]md|QA-[A-Z0-9-]+[.]json)$ ]] || { echo "Unexpected guide filename: $f" >&2; return 1; }
    test -f "$self/docs/$f" && ! test -L "$self/docs/$f" || { echo "Missing or linked guide: $f" >&2; return 1; }
    cp "$self/docs/$f" "$dest/docs/$f" || return 1
  done < "$self/packaging/GUIDE-FILES.txt"
  cp "$self/packaging/USAGE.txt" "$dest/README.txt"
}
