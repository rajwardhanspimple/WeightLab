#!/usr/bin/env bash
set -euo pipefail
# Local offline compiler path for environments with matching Debian Qt runtime and headers.
# CMake is the supported general cross-platform build path.
cd "$(dirname "$0")"
sdk="${QT_HEADERS:-.sdk/qt/usr/include/x86_64-linux-gnu/qt5}"
eigen="${EIGEN_HEADERS:-/usr/include/eigen3}"
tmp="build"
mkdir -p "$tmp"
cxx="${CXX:-g++}"
flags=(-std=c++17 -O2 -fPIC -Wall -Wextra -Werror=return-type -I"$sdk" -I"$sdk/QtCore" -I"$sdk/QtGui" -I"$sdk/QtWidgets" -I"$eigen")
"$cxx" "${flags[@]}" -c src/core.cpp -o "$tmp/core.o"
"$cxx" "${flags[@]}" -c src/studio.cpp -o "$tmp/studio.o"
"$cxx" "${flags[@]}" -c src/main.cpp -o "$tmp/main.o"
"$cxx" "${flags[@]}" -c src/architecture.cpp -o "$tmp/architecture.o"
"$cxx" "${flags[@]}" -c src/transfer-review.cpp -o "$tmp/transfer-review.o"
"$cxx" "${flags[@]}" -c src/basis-alignment.cpp -o "$tmp/basis-alignment.o"
"$cxx" "$tmp/transfer-review.o" "$tmp/architecture.o" "$tmp/core.o" "$tmp/studio.o" "$tmp/main.o" "$tmp/basis-alignment.o" -Wl,-l:libQt5Widgets.so.5 -Wl,-l:libQt5Gui.so.5 -Wl,-l:libQt5Core.so.5 -o "$tmp/weightlab-studio"
