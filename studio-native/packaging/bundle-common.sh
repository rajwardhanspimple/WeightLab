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
  cp "$self/README.md" "$dest/README.md"
  cp "$self/docs/NO-TRAINING-TRANSFERS.md" "$dest/docs/"
  cp "$self/docs/TENSOR-FOCUS.md" "$self/docs/QA-TENSOR-FOCUS.json" "$dest/docs/"
  cp "$self/docs/INSTALLING.md" "$dest/docs/"
  cp "$self/docs/GRANITE-EXPERT-EXPORT.md" "$self/docs/QA-GRANITE-EXPERT.json" "$self/docs/QA-SMOLLM2.json" "$dest/docs/"
  cp "$self/docs/EVIDENCE-DESK.md" "$self/docs/OBSERVED-ROUTING.md" "$self/docs/QA-OBSERVED-ROUTING.json" "$dest/docs/"
  cp "$self/docs/COMBINE-SHARDS.md" "$dest/docs/"
  cp "$self/docs/INDEX-CATALOG.md" "$self/docs/QA-KIMI-CATALOG.json" "$dest/docs/"
  cp "$self/docs/QA-CATALOG-FINDER.json" "$dest/docs/"
  cp "$self/docs/EXPERT-INTERCHANGE.md" "$self/docs/QA-EXPERT-INTERCHANGE.json" "$dest/docs/"
  cp "$self/docs/PROBE-LAB.md" "$self/docs/QA-GRANITE-PROBES.json" "$dest/docs/"
  cp "$self/docs/QUANT-LENS.md" "$self/docs/QA-QUANT-LENS.json" "$dest/docs/"
  cp "$self/docs/WIDTH-STUDY.md" "$self/docs/QA-GRANITE-WIDTH-STUDY.json" "$dest/docs/"
  cp "$self/docs/EXPERT-ORBIT.md" "$self/docs/QA-EXPERT-ORBIT.json" "$dest/docs/"
  cp "$self/docs/CAUSAL-BLOCK-REPLAY.md" "$self/docs/QA-GRANITE-CAUSAL-BLOCK.json" "$dest/docs/"
  cp "$self/docs/ROUTER-REDIRECT.md" "$self/docs/QA-GRANITE-ROUTER.json" "$dest/docs/"
  cp "$self/docs/ROUTED-STUDY.md" "$self/docs/QA-GRANITE-ROUTED-STUDY.json" "$dest/docs/"
  cp "$self/packaging/USAGE.txt" "$dest/README.txt"
  (cd "$dest" && sha256sum fixtures/* > SYNTHETIC-SHA256SUMS.txt)
}
