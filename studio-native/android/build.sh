#!/usr/bin/env bash
# Linux host, Android SDK 35, NDK r27c, JDK 17+, Qt 6.8.3. No Gradle, web server or WebView.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
studio=$(dirname "$here")
build=${BUILD_DIR:-"$studio/build/android"}
mkdir -p "$build"
cd "$build"
build=$PWD
qt=${QT_ROOT:?Set QT_ROOT to the directory containing gcc_64 and both Qt Android kits}
export PATH="$ANDROID_HOME/build-tools/35.0.0:$JAVA_HOME/bin:$PATH"
qjs="$build/quickjs-2025-09-13"
if [[ ! -e quickjs.tar.xz ]]; then
  curl -fLsS https://bellard.org/quickjs/quickjs-2025-09-13-2.tar.xz -o quickjs.tar.xz
fi
echo '996c6b5018fc955ad4d06426d0e9cb713685a00c825aa5c0418bd53f7df8b0b4  quickjs.tar.xz' | sha256sum -c -
tar xf quickjs.tar.xz
for abi in arm64-v8a x86_64; do
  "$qt/android_${abi//-/_}/bin/qt-cmake" -S "$studio" -B "$abi" -G Ninja \
    -DQT_HOST_PATH="$qt/gcc_64" -DCMAKE_BUILD_TYPE=Release -DANDROID_ABI="$abi" \
    -DANDROID_PLATFORM=android-28 -DANDROID_NDK="$ANDROID_NDK_ROOT" \
    -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON -DANDROID_SDK_ROOT="$ANDROID_HOME" \
    -DCMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG"
  cmake --build "$abi" --target weightlab-studio -j "${JOBS:-2}"
  "$here/compile-engine.sh" "$abi" "$qjs" "$abi/libweightlab.so"
done
export QT_ROOT="$qt"
"$here/package.sh"
