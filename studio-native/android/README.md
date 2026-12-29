# WeightLab for Android

The touch editor uses native Android views. A local QuickJS runtime runs WeightLab's shared binary codecs. Advanced Studio uses the same C++ Qt Widgets application as desktop. The APK requests no network or broad storage permissions.

WeightLab is Apache-2.0. The example is an excerpt of Qwen2.5-0.5B from Alibaba Cloud, distributed under Apache-2.0. See LICENSE, NOTICE and LICENSING.md. QuickJS is MIT licensed. Studio dynamically links the unmodified Qt 6.8.3 Android shared libraries under the LGPLv3. See GPL-3, LGPL-3 and QuickJS-LICENSE in the APK assets. Qt sources are available at https://download.qt.io/archive/qt/6.8/6.8.3/submodules/qtbase-everywhere-src-6.8.3.tar.xz . Substitute compatible builds in the Qt kits and rebuild and sign the APK below to replace these libraries. Reverse engineering for debugging such changes is permitted.

## Try it

Use the APK from a successful [Native Android build](https://github.com/rajwardhanspimple/WeightLab/actions/workflows/android.yml) on Android 9 or later, ARM64 or x86-64. CI signs each test build with a temporary key. Export your work before uninstalling a previous build with a different key. Uninstalling removes private files.

1. The app opens the real Qwen attention excerpt. Tap a square, swipe the matrix to move or use **Go to**. Rows and columns start at zero. **Numbers** zooms in.
2. Choose **Edit value**, enter a finite number, check the stored value and apply. Undo, redo and restore operate on the working session. Changes are lost when you leave the session.
3. **Export copy** checks your edits and asks where to save the file. Reopen it with **Open file**. Export each shard separately and preserve the original names in a new folder if using an index.
4. **Open file** copies selected documents to private storage. Select all SafeTensors parts together. Keep room for the original working copy and a staged export. **More → Workspace** also lets you save native Studio outputs and delete private copies.
5. **Advanced Studio** opens the working file in landscape. It uses the desktop controls and can be dense on small phones. Save and reopen first to carry edits into Studio.

## Scope

The editor reads SafeTensors and GGUF in windows. ONNX and NumPy are loaded in memory and limited to 24 MiB per file. Edit F32, F16 and BF16. Other types are inspection only. Multi-dimensional grids flatten all axes except the last. ONNX and NumPy exports rewrite the container, reopen it and check tensor bytes. No inference or model-quality check is implied. Studio handles its own native checkpoint and expert archive formats.

Android has no browser-only WebGL editors, live Hub catalog, desktop command line or browser project imports. The Android file picker creates private copies. Browser sessions and native Studio changes do not sync automatically. Keep important source files separately.

## Rebuild on Linux x64

Use JDK 17 or 21, CMake 3.22+, Ninja, Python 3, zip, Node.js and Bun. Set JAVA_HOME, ANDROID_HOME and ANDROID_NDK_ROOT. Install SDK platform 35, SDK build-tools 35.0.0 and NDK r27c. Use a Debian or Ubuntu host with GPL-3 and LGPL-3 in /usr/share/common-licenses. From the project root run

```sh
bun install --frozen-lockfile --ignore-scripts
python3 -m venv /tmp/weightlab-qt
source /tmp/weightlab-qt/bin/activate
pip install aqtinstall==3.3.0
aqt install-qt linux desktop 6.8.3 linux_gcc_64 --archives qtbase icu -O /tmp/Qt
aqt install-qt linux android 6.8.3 android_arm64_v8a --archives qtbase -O /tmp/Qt
aqt install-qt linux android 6.8.3 android_x86_64 --archives qtbase -O /tmp/Qt
export QT_ROOT=/tmp/Qt/6.8.3
studio-native/android/build.sh
```

The script verifies the QuickJS source hash and signs studio-native/build/android/WeightLab.apk. The default test key stays in the ignored build directory. For persistent signing use a private WEIGHTLAB_KEYSTORE and WEIGHTLAB_STOREPASS outside the repository. Never publish a private key.
