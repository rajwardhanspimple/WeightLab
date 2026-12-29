# Install WeightLab Studio

For a first look without installing Studio, [open the browser app](https://rajwardhanspimple.github.io/WeightLab/WeightLab.html). It runs on your device and starts with a sample. Studio is a separate desktop application.

## Preview 3

Choose the [Preview 3 release](https://github.com/rajwardhanspimple/WeightLab/releases/tag/v0.1.0-preview.3) and compare the download with its `SHA256SUMS.txt`.

- For the browser app, save `WeightLab.html` and open it in a modern desktop browser. Explore includes a Qwen2.5-0.5B excerpt and needs no installation.
- On Windows x64, check the portable ZIP with `Get-FileHash .\WeightLabStudio-0.1.0-preview.3-Windows-x64.zip -Algorithm SHA256`, extract the whole folder and open `WeightLabStudio.exe`. Keep all runtime files together.
- On Ubuntu 24.04, check `dpkg --print-architecture` and choose the matching amd64 or arm64 DEB. For example, on amd64 run `sha256sum weightlab-studio_0.1.0-preview.3_ubuntu24.04_amd64.deb`, compare the digest and install with `sudo apt install ./weightlab-studio_0.1.0-preview.3_ubuntu24.04_amd64.deb`. Launch `weightlab-studio`. The internal package version contains the build commit, so check the release notes if apt reports a downgrade.

## Earlier downloads for Preview 2

[Studio 0.1.0 Preview 2](https://github.com/rajwardhanspimple/WeightLab/releases/tag/v0.1.0-preview.2) is a prerelease from [source revision `1ec3a0e1d4`](https://github.com/rajwardhanspimple/WeightLab/commit/1ec3a0e1d40e0ecbb01b5b884b9b284a5a9520db). Download the package for your platform and compare its SHA-256 digest with [`SHA256SUMS.txt`](https://github.com/rajwardhanspimple/WeightLab/releases/download/v0.1.0-preview.2/SHA256SUMS.txt) before opening it.

- **Windows x64:** Download the [portable ZIP](https://github.com/rajwardhanspimple/WeightLab/releases/download/v0.1.0-preview.2/WeightLabStudio-0.1.0-preview.2-Windows-x64.zip). In PowerShell, use `Get-FileHash .\WeightLabStudio-0.1.0-preview.2-Windows-x64.zip -Algorithm SHA256`. Extract the entire archive and open `WeightLabStudio.exe`. Keep its DLLs, `qt.conf` and `platforms` beside it. Preview 2 does not have an MSI or require an installer; remove the extracted folder to remove the portable app.
- **Ubuntu 24.04 amd64:** Download the [DEB](https://github.com/rajwardhanspimple/WeightLab/releases/download/v0.1.0-preview.2/weightlab-studio_0.1.0-preview.2_ubuntu24.04_amd64.deb). In the download directory, use `sha256sum weightlab-studio_0.1.0-preview.2_ubuntu24.04_amd64.deb` to compare the digest, then install with `sudo apt install ./weightlab-studio_0.1.0-preview.2_ubuntu24.04_amd64.deb` and launch `weightlab-studio`. See the release notes if apt reports a downgrade from Preview 1. Remove with `sudo apt remove weightlab-studio`.
- **Other platforms:** No ARM64 or macOS package is published for Preview 2. [Preview 1](https://github.com/rajwardhanspimple/WeightLab/releases/tag/v0.1.0-preview.1) is a separate, older prerelease and has an unsigned Windows x64 MSI.

The checksum confirms the downloaded file matches the published manifest; it is not a code signature or proof of a clean install. Do not disable operating system security features. The public release and a hosted CI artifact are distinct; testing one does not certify the other.

## Developer CI previews

Download the artifact for the exact reviewed source revision from the matching **Native Studio Verify** or **Ubuntu ARM64 package** run. The notes below name the packages and the checks that gate them; a build artifact appearing is not itself evidence its separate clean-consumer job passed. These time-limited CI artifacts are separate from the public prereleases above.

**Windows x64:** download the artifact named `weightlab-studio-windows-x64`, unzip the outer GitHub artifact, and verify the supplied inner ZIP's digest with `Get-FileHash .\WeightLabStudio-Windows-x64.zip -Algorithm SHA256`. Extract that inner archive completely and open **WeightLabStudio.exe**; it launches the native GUI without a console window. Keep all DLLs, `qt.conf` and `platforms` beside it. The console sibling `weightlab-studio.exe` supplies machine-readable `--inspect` and `--plan-transfer`. The package includes dynamic Qt platform plugins, bundled dependency hashes and the supplying MSYS2 package information/notices. Do not turn off Windows security features. Delete the extracted folder to remove the CI preview.

**Ubuntu 24.04 (64-bit):** run `dpkg --print-architecture` and choose the matching artifact. For `arm64`, use `weightlab-studio-ubuntu-24.04-arm64` from **Ubuntu ARM64 package** after both the build and clean install jobs pass. For `amd64`, use `weightlab-studio-ubuntu-24.04-amd64` from **Native Studio Verify**. Unzip the chosen artifact. In the extracted directory run `sha256sum -c ./*.deb.sha256`, then `sudo apt install ./weightlab-studio_*.deb` and open **WeightLab Studio** in the desktop menu or run `weightlab-studio`. Apt installs runtime libraries through your distribution; no Qt SDK, compiler or Python is an application dependency. Remove with `sudo apt remove weightlab-studio`. Other distributions need a matching build; this package is not a universal Linux executable.

**First open:** choose **Open checkpoint**, then a local SafeTensors, supported GGUF, MOEX archive, or a materialized shard-set index. If you have no model handy, open `examples/Qwen2.5-0.5B-excerpt.safetensors` on Windows or `/usr/share/weightlab-studio/examples/Qwen2.5-0.5B-excerpt.safetensors` on Ubuntu. This file contains 12,288 trained attention weights from layer 0. It supports inspection only and cannot run inference. No network or sign-in is used by the application. Existing output paths are never overwritten.

**Consumer verification in CI:** the separate Windows job starts a new runner without checking out source or installing MSYS2/Qt; isolates PATH from SDKs and clears Qt overrides; runs the self-test suite using separate CI inputs; and launches the actual Windows-subsystem executable with the native Win32 Qt platform to generate a PNG. The Linux amd64 job installs the .deb into a stock Ubuntu container without a compiler or source checkout, runs the suite as an unprivileged user, and starts the installed desktop application on an X11 virtual display. The ARM64 workflow separately checks the compiled AArch64 ELF and package architecture, then verifies the artifact digest, installs in a stock ARM64 Ubuntu container, and checks an unprivileged launch under Xvfb. These tests do not establish physical-monitor behavior, GPU performance, signed release status, app-store certification or compatibility with every OS build. Workflow artifacts expire; they are not permanent public download links.

For developers: `--ui-smoke NEW.png [--open MODEL]` runs the real application/plugin, waits for a successful model open where requested, writes one actual native window capture and exits. It refuses existing capture paths.

## Verified example

[Historical run 51447710438](https://github.com/rajwardhanspimple/WeightLab/actions/runs/51447710438) on [exact PR #40 source 1e82c8b](https://github.com/rajwardhanspimple/WeightLab/commit/1e82c8b7743dd6fec02e253f1e01f792590a6cde) passed **four** distinct gates: hosted Linux and Windows native build/runtime, Ubuntu stock consumer install/launch, and PATH-isolated Windows extracted-GUI launch. This records that exact revision, not every subsequent pull request. Open the run for the source you actually plan to install, confirm all four jobs, and verify its inner package digest. CI artifacts can expire. This historical run does not test the public release assets or your physical workstation. Neither installation nor the native verification run trains a model.

**Offline guide:** Open Ctrl+K → Browse offline workflow guide before loading anything, or use the console binary with `--help` or `--help --plan-transfer`. The [complete command reference](COMMANDS.md) and [receipt guide](RUN-LEDGER.md) are included in the extracted Windows `docs` directory or `/usr/share/weightlab-studio/docs` on Ubuntu.
