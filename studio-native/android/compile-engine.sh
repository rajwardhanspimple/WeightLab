#!/usr/bin/env bash
set -eu
abi=$1
qjs=$2
out=$3
case "$abi" in
  arm64-v8a) triple=aarch64 ;;
  x86_64) triple=x86_64 ;;
  *) exit 1 ;;
esac
"$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin/${triple}-linux-android28-clang" \
  -shared -fPIC -O2 -fwrapv -DNDEBUG -D_GNU_SOURCE -DCONFIG_VERSION='"2025-09-13"' \
  -Wl,-z,max-page-size=16384 -Wl,--no-undefined -Wl,-soname,libweightlab.so -I"$qjs" \
  "$qjs"/{quickjs,dtoa,libregexp,libunicode,cutils}.c "$(dirname "$0")/engine.c" -lm -o "$out"
