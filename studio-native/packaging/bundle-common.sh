#!/usr/bin/env bash
# Only these tiny synthetic fixtures are part of the self-check. No training
# data, downloaded weights, scripts or private bindings enter a package.
copy_bundle_data() {
  local fixtures="$1" dest="$2" self="$3" f
  mkdir -p "$dest/fixtures" "$dest/docs"
  for f in small.safetensors small.binding.json small-e0.moex repacked.safetensors repacked.binding.json derived.safetensors derived.binding.json; do
    test -f "$fixtures/$f" || { echo "Missing synthetic fixture: $f" >&2; return 1; }
    cp "$fixtures/$f" "$dest/fixtures/$f"
  done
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
  (cd "$dest" && sha256sum fixtures/* > SYNTHETIC-SHA256SUMS.txt)
}
