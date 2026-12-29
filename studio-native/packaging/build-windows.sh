#!/usr/bin/env bash
# Run under MSYS2 UCRT64 with its built native binaries. Never take Windows
# system DLLs from the host or recursively copy an entire developer SDK.
set -euo pipefail
test "$#" -eq 3 || { echo "Usage: $0 BUILD_DIRECTORY QWEN_EXCERPT NEW_OUTPUT_DIRECTORY" >&2; exit 2; }
test "${MSYSTEM:-}" = UCRT64 || { echo "UCRT64 required" >&2; exit 2; }
self=$(cd "$(dirname "$0")/.." && pwd); source "$self/packaging/bundle-common.sh"
build=$(realpath "$1"); sample=$(realpath "$2"); output="$3"; test ! -e "$output"; mkdir -p "$output"
root=$(realpath "$output"); prefix="${MINGW_PREFIX:?}"; systemDir=$(cygpath "${WINDIR:?}")/System32
mkdir -p "$root/platforms" "$root/third-party"
cp "$build/weightlab-studio.exe" "$build/WeightLabStudio.exe" "$root/"
copy_bundle_data "$sample" "$root" "$self"
qmake_tool=$(command -v qmake-qt5 || command -v qmake)
plugins=$(cygpath -u "$("$qmake_tool" -query QT_INSTALL_PLUGINS | tr -d '\r')")
for plug in qwindows qoffscreen; do cp "$plugins/platforms/$plug.dll" "$root/platforms/"; done
printf '[Paths]\nPrefix=.\nPlugins=.\n' > "$root/qt.conf"
declare -A bundled=() libs=() owners=()
for file in "$prefix"/bin/*.dll; do name=${file##*/}; libs[${name,,}]="$file"; done
queue=("$root/weightlab-studio.exe" "$root/WeightLabStudio.exe" "$plugins/platforms/qwindows.dll" "$plugins/platforms/qoffscreen.dll")
for ((i=0;i<${#queue[@]};++i)); do
  file=${queue[i]}
  if [[ $file = "$prefix"/* ]]; then owner=$(pacman -Qoq "$file"); owners["$owner"]=1; fi
  imports=$(objdump -p "$file" | awk '/DLL Name:/{print $3}' | tr -d '\r')
  test -n "$imports" || { echo "Cannot read imports: $file" >&2; exit 1; }
  while IFS= read -r name; do
    key=${name,,}
    if [[ -n ${libs[$key]:-} ]]; then
      [[ -z ${bundled[$key]:-} ]] || continue
      bundled[$key]=1; dep=${libs[$key]}; cp "$dep" "$root/${dep##*/}"; queue+=("$dep")
    elif [[ $key = api-ms-win-* || $key = ext-ms-win-* || -f "$systemDir/$name" ]]; then :
    else echo "Unresolved PE import: $name in $file" >&2; exit 1
    fi
  done <<< "$imports"
done
# Include exact package versions, vendor notices/license files supplied by
# those packages and links to the corresponding MSYS2 source recipes.
for owner in "${!owners[@]}"; do
  dest="$root/third-party/$owner"; mkdir -p "$dest"
  LC_ALL=C pacman -Qi "$owner" > "$dest/PACKAGE.txt"
  printf 'https://packages.msys2.org/package/%s\n' "$owner" > "$dest/SOURCE.txt"
  # ICU 79.1 does not supply a notice under the MSYS2 share/licenses directory.
  # https://github.com/unicode-org/icu/blob/release-79.1/LICENSE
  if [[ $owner == mingw-w64-ucrt-x86_64-icu ]]; then
    version=$(LC_ALL=C pacman -Q "$owner")
    [[ $version == "$owner 79.1-"* ]] || {
      echo "Review the ICU notice for $version before packaging." >&2
      exit 1
    }
    cp "$self/packaging/ICU-79.1-LICENSE.txt" "$dest/"
  fi
  while IFS= read -r p; do
    [[ -f $p && $p = */share/licenses/* ]] || continue
    path="${p#*/share/licenses/}"; mkdir -p "$dest/$(dirname "$path")"; cp "$p" "$dest/$path"
  done < <(pacman -Qlq "$owner")
done
test -f "$root/third-party/mingw-w64-ucrt-x86_64-qt5-base/qt5-base/LICENSE.LGPL3"
printf '%s\n' 'Runtime libraries remain dynamically replaceable. See the included LICENSE, NOTICE and LICENSING.md for the project source grant. These vendor notices grant no additional rights or binary redistribution clearance.' > "$root/third-party/NOTICE.txt"
(cd "$root" && find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt)
printf 'Bundled %d non-system DLL imports from %d provider packages.\n' "${#bundled[@]}" "${#owners[@]}"
