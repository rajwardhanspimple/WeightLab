#!/usr/bin/env bash
# Usage: build-deb.sh RELEASE_BINARY SYNTHETIC_FIXTURES OUTPUT_DIR [VERSION]
set -euo pipefail
test "$#" -ge 3 && test "$#" -le 4 || { echo "Usage: $0 BINARY FIXTURES OUTPUT_DIR [VERSION]" >&2; exit 2; }
self=$(cd "$(dirname "$0")/.." && pwd)
source "$self/packaging/bundle-common.sh"
bin=$(realpath "$1"); fixtures=$(realpath "$2"); mkdir -p "$3"; out=$(realpath "$3")
version=${4:-0.1.0}; [[ $version =~ ^[0-9][0-9a-zA-Z.+:~-]*$ ]] || exit 2
arch=$(dpkg --print-architecture); tmp=$(mktemp -d); trap 'rm -rf -- "$tmp"' EXIT
root="$tmp/root"; share="$root/usr/share/weightlab-studio"
mkdir -p "$root/DEBIAN" "$root/usr/bin" "$root/usr/share/applications" "$root/usr/share/icons/hicolor/scalable/apps" "$tmp/debian"
install -m755 "$bin" "$root/usr/bin/weightlab-studio"
install -m644 "$self/packaging/io.weightlab.Studio.desktop" "$root/usr/share/applications/"
install -m644 "$self/packaging/io.weightlab.Studio.svg" "$root/usr/share/icons/hicolor/scalable/apps/"
copy_bundle_data "$fixtures" "$share" "$self"
# Derive exact ABI package names and minimum versions on the build release.
printf 'Source: weightlab-studio\nSection: science\nPriority: optional\nMaintainer: WeightLab Studio <noreply@localhost>\nStandards-Version: 4.6.0\n\nPackage: weightlab-studio\nArchitecture: any\nDescription: Native checkpoint atlas\n' > "$tmp/debian/control"
deps=$(cd "$tmp" && dpkg-shlibdeps -O -e"$root/usr/bin/weightlab-studio" | sed -n 's/^shlibs:Depends=//p')
test -n "$deps" || { echo "Unresolved runtime dependencies" >&2; exit 1; }
cat > "$root/DEBIAN/control" <<META
Package: weightlab-studio
Version: $version
Architecture: $arch
Maintainer: WeightLab Studio <noreply@localhost>
Section: science
Priority: optional
Depends: $deps
Description: Local-first native tensor atlas and expert transfer review
 Inspect SafeTensors, supported GGUF and verified MOEX archives without Python.
 Includes small synthetic controls, not trained model weights.
META
find "$root" -type d -exec chmod 755 {} +
chmod 644 "$root/DEBIAN/control"
dpkg-deb --root-owner-group --build "$root" "$out/weightlab-studio_${version}_${arch}.deb"
(cd "$out" && sha256sum "weightlab-studio_${version}_${arch}.deb" > "weightlab-studio_${version}_${arch}.deb.sha256")
