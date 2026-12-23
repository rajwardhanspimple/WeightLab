# WeightLab Studio — native desktop candidate

A C++17/Qt Widgets workbench for local checkpoint inspection, verified expert export, and no-training slot cloning. No embedded web runtime, no Python, no remote service, no model inference. The application starts empty rather than inventing data. This native source is a private candidate independent of the existing archived browser application; it does not change the original checkpoint or its source archive.

## Build

Use a C++17 toolchain, CMake 3.18+, and Qt 5.15 Core/Gui/Widgets development packages.

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build --config Release --parallel

On Linux run build/weightlab-studio. On Windows with Visual Studio multi-config generators run build/Release/weightlab-studio.exe. Use the Qt deployment tool (windeployqt) from the same Qt SDK for redistribution and honor Qt's licensing requirements. Windows is a target, not yet a verified runtime result. Qt is linked dynamically where provided; this source does not elect a WeightLab license.

## Features

- Local SafeTensors and little-endian GGUF v2/v3 header parsing, with bounded, validated file ranges. No whole-model load for inspection; preview is a bounded exact prefix, and unsupported quantized layouts display raw bytes rather than invented weights.
- MOEX v2 reader verifies its exact header, contract, manifest hash, ordered chunk dependencies and every payload hash. Unsupported versions and malformed data fail closed.
- Stack, exploded and isolated layer views are interactive native 3D orthographic diagrams of real tensor structure. Each overview block represents a tensor role within a layer or consecutive group. Isolated view uses individual tensor blocks; geometry is a logarithmic storage diagram, not learned activation or synapse geometry. Isolated view pages up to 96 tensor blocks and always includes the selected tensor; navigate with Previous/Next or search the complete model hierarchy to select a different page. Role labels follow explicit supported naming rules for decoder-style language layers; encoder/decoder Switch namespaces are not yet grouped. Shared-expert input gating is separate from routed-expert selection, and fused GGUF experts, score correction bias and FP8 inverse-scale sidecars have explicit roles; unrecognized names remain Other; every actual role appears in the adaptive legend.
- File SHA-bound export of exact single-slot SwiGLU expert from split or stacked single-file SafeTensors with an original WeightLab binding v2. F32/F16/BF16 and the v2 narrow NVFP4 dialect including all scale sidecars; source/target operators are not guessed from filename. Original router and original checkpoint are never modified. Export creates a new file, reads back the result and verifies all chunks, refuses existing destination. No generalized cross-family transplant or GGUF-to-MOEX conversion is claimed. Native MOEX previews recheck the selected chunk from the same stream as the sample, and a changed source invalidates the selection and binding. Open, bind and export through the GUI use a cancelable worker with local progress.
- Searchable hierarchy, inspector, exact bounded prefix sample and heatmap, keyboard mode switching (Alt+1/2/3), drag orbit, wheel zoom, arrow rotation and R to fit. Local-only operation.

## Short desktop screens

Short windows compact the decorative header and secondary captions, not the font sizes or interactive controls. The inspector remains independently scrollable. Startup size respects the available desktop work area, and expanding the window restores the full layout.

## No-training expert slot clone

This operation clones an existing expert slot into another slot of **the same bound checkpoint**, or a same-precision declared repack that independently reproduces the source slot. It does not insert foreign experts, invent a hidden-basis mapping, train, or adapt a router. Equal shapes alone do not establish compatibility.

1. Open the target SafeTensors checkpoint and load its trusted binding. In the inspector, choose **Compare incoming expert…**, select a verified MOEX v2 archive, and choose the destination slot.
2. Inspect source and target identities, the three projection ranges (or all required NVFP4 sidecars), affected and protected byte counts, and whether each range will actually change. **Copy plan JSON** provides full offsets and digests.
3. For an allowed plan only, **Stage new checkpoint…** writes another file after rechecking both inputs. Every protected byte range, the unchanged header, and every requested projection are re-read and verified. Existing output paths are refused. The source checkpoint, router and archive stay untouched. Behavior and model quality are unvalidated.
4. The completion dialog contains the new file digest and detailed JSON receipt. **Copy updated binding JSON** identifies the verified output for further inspection/export. This does not certify any model capability. Keep the original binding for the original file.

A read-only, display-free CLI emits the same plan as JSON:

    weightlab-studio --plan-transfer ARCHIVE.moex TARGET.safetensors TARGET.binding.json SLOT

Exit 0 means the described byte operation is supported; 3 means the verified inputs are incompatible or unsupported; 1 means parsing/validation failed; 2 means invalid command arguments. Only same-precision transfers are currently supported. Operations are bounded to one SafeTensors file up to 4 GiB. Cross-model, cross-basis, shard-set and arbitrary quantization/precision transfers are not implemented.

## Verification

The executable's integrated smoke and native tests use the original source archive's tests/fixtures/checkpoint-format folder. Tests intentionally use bundled **synthetic controls**, not trained model data.

    QT_QPA_PLATFORM=offscreen build/weightlab-studio --self-test /path/to/WeightLab/tests/fixtures/checkpoint-format --proof-dir /path/to/new-proof

The suite checks known SafeTensors and MOEX bytes, exact cross-implementation v2 fixture parity, stacked projection parity, simple GGUF axes/values, invalid-file refusal, non-overwrite, source integrity, and actual Qt widget rendering and interactions. It produces screenshots of the real application. A hardware display, broader model variants, full training/inference, Windows runtime, and large checkpoint performance remain unverified. Compact 1100×730 and 1024×768 inspector geometry is tested; larger layer paging and cancellable work are exercised by native synthetic controls.

The original project remains private and UNLICENSED pending rights-holder decisions. No publication or license grant is implied.
