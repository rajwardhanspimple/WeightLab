# Native Linux and Windows verification

The private repository now has a dedicated GitHub Actions workflow for the C++/Qt native Studio. This is not a claim about runner results or a signed Windows installer. Do not call Windows verified until its actual native process and all tests succeed.

- The workflow validates the committed original source ZIP hash first, extracts its existing synthetic controls (not trained checkpoint weights), and compiles the new studio with Qt 5.15.
- Linux uses native GNU C++ and Qt development packages on Ubuntu. Windows runs a real x64 Windows process via the UCRT64 toolchain, native Qt DLLs and the official [MSYS2 Qt 5 package](https://packages.msys2.org/packages/mingw-w64-ucrt-x86_64-qt5-base). There is no Python test or build script in this new studio.
- Both platforms run the test executable twice, normal DPI and 125% Qt scaling. Actual PNG proof and stdout are retained privately as seven-day Actions artifacts. Fixture screenshots remain explicitly synthetic.
- Actions are pinned to full SHA. The workflow has read-only contents permission, no persisted credential, external publication, new license or release signing. Third-party MSYS2 setup is its [official action](https://github.com/msys2/setup-msys2) pinned to the verified current v2 ref 44f5200f40cc9c28b5d3fdc83540783f92d61f5e.
- Real GPU performance, hardware desktop testing, large-model behavior and distribution signing remain separate verification gates. Same-byte MOEX results establish data integrity, not model skill or output quality.

The native and consumer package jobs are separate. The Linux build audits the console directory, synthetic operations, and every bundled local guide against the actual extracted .deb. The clean Windows job launches without the build SDK and requires every workflow guide to exist in the private bundle. The native runtime does not require Node; it is used only for the build-side QA audit. For evidence scope and after-run recording, see the [current run ledger](RUN-LEDGER.md).

## Reproduction

On an Ubuntu host with the dependencies installed or a Windows UCRT64 shell with matching MSYS2 Qt 5 packages:

    (cd archives && sha256sum -c SHA256SUMS.txt)
    mkdir ci-fixtures
    (cd ci-fixtures && cmake -E tar xf ../archives/WeightLab-v2.6-Basalt.zip)
    cmake -S studio-native -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release
    cmake --build build-native --parallel 2
    QT_QPA_PLATFORM=offscreen ./build-native/weightlab-studio --self-test ci-fixtures/WeightLab/tests/fixtures/checkpoint-format --proof-dir proof/ci-local

On Windows add .exe to the executable. The exact run state will be recorded separately after CI reports back.
