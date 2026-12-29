#!/usr/bin/env bash
# Invoked from the build directory after both native ABIs are linked.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
studio=$(dirname "$here")
root=$(dirname "$studio")
build=$PWD
qt=$QT_ROOT
platform="$ANDROID_HOME/platforms/android-35/android.jar"
pack=$(mktemp -d "$build/package.XXXXXX")
mkdir -p "$pack"/{gen,classes,dex,assets,res,lib}
for abi in arm64-v8a x86_64; do
  stage="$pack/$abi"
  mkdir -p "$stage/libs/$abi"
  cp "$abi/libweightlab-studio_$abi.so" "$stage/libs/$abi/"
  "$qt/gcc_64/bin/androiddeployqt" --input "$build/$abi/android-weightlab-studio-deployment-settings.json" \
    --output "$stage" --android-platform android-35 --aux-mode --release
  cp -r "$stage/libs/$abi" "$pack/lib/"
  cp "$abi/libweightlab.so" "$pack/lib/$abi/"
  if [[ -d "$stage/assets" ]]; then cp -r "$stage/assets/." "$pack/assets/"; fi
done
cd "$pack"
cp -r "$here/res/." res/
python3 - <<'PY'
import xml.etree.ElementTree as xml
arm = xml.parse("arm64-v8a/res/values/libs.xml")
other = xml.parse("x86_64/res/values/libs.xml")
for array in arm.findall("array"):
    array.extend(other.find("array[@name='%s']" % array.get("name")))
arm.write("res/values/libs.xml", encoding="utf-8", xml_declaration=True)
PY
source "$studio/packaging/bundle-common.sh"
copy_bundle_data "$root/src/core/Qwen2.5-0.5B-excerpt.safetensors" "$pack/assets" "$studio"
cp "$build/quickjs-2025-09-13/LICENSE" assets/QuickJS-LICENSE
cp /usr/share/common-licenses/{GPL-3,LGPL-3} "$here/README.md" assets/
cp "$ANDROID_NDK_ROOT/NOTICE" assets/NDK-NOTICE
"$root/node_modules/.bin/esbuild" "$here/codec.ts" --bundle --platform=neutral --target=es2022 --minify --outfile=shared.js
cat "$here/utf8.js" shared.js > assets/codec.js
aapt2 compile --dir res -o resources.zip
aapt2 link -o unsigned.apk --manifest "$here/AndroidManifest.xml" -I "$platform" --java gen -A assets resources.zip
jarfile="$qt/android_arm64_v8a/jar/Qt6Android.jar"
bindings="$qt/android_arm64_v8a/src/android/java/src/org/qtproject/qt/android/bindings"
javac --release 8 -cp "$platform:$jarfile" -d classes gen/org/weightlab/R.java "$here"/java/*.java "$bindings"/Qt{Application,Activity}.java
jar cf app.jar -C classes .
d8 --min-api 28 --lib "$platform" --output dex app.jar "$jarfile"
cp dex/classes.dex .
zip -q -r unsigned.apk classes.dex lib/
zipalign -P 16 -f 4 unsigned.apk aligned.apk
keystore=${WEIGHTLAB_KEYSTORE:-"$build/test.jks"}
if [[ -z "${WEIGHTLAB_KEYSTORE:-}" && ! -f "$keystore" ]]; then
  keytool -genkeypair -keystore "$keystore" -storepass android -keypass android -alias weightlab \
    -keyalg RSA -keysize 3072 -validity 3650 -dname 'CN=WeightLab Android Test'
fi
export WEIGHTLAB_STOREPASS=${WEIGHTLAB_STOREPASS:-android}
apksigner sign --ks "$keystore" --ks-pass env:WEIGHTLAB_STOREPASS --out "$build/WeightLab.apk" aligned.apk
apksigner verify --verbose "$build/WeightLab.apk"
sha256sum "$build/WeightLab.apk"
