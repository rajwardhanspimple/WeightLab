# Use a verified expert with a SafeTensors reader

Open a verified WeightLab MOEX v2 archive. Press **Ctrl+K**, search **Exchange MOEX**, choose **Exchange MOEX and standalone SafeTensors**, then give the copy a new filename. The output is a normal SafeTensors file. Readers can inspect the expert's actual stored tensors without implementing MOEX. It is **one expert**, not a loadable language-model checkpoint, and contains no router.

To reconstruct the original archive, open the standalone tensor file, invoke the same action, and save a new .moex. The receipt shows each dependency and digest. This is lossless container interchange. It does not cast, re-quantize, repair weights, change routing, or create a target binding.

    weightlab-studio --bridge-expert original.moex exported-expert.safetensors
    weightlab-studio --bridge-expert exported-expert.safetensors restored.moex

Each argument is local, and the destination must not exist. The native reader verifies the complete source archive. The output follows the [SafeTensors header and payload format](https://github.com/safetensors/safetensors/blob/main/README.md). Its tensor names, shapes, dtypes and exact bytes are the corresponding v2 chunk contracts. Floating-point capsules expose gate.weight, up.weight and down.weight. The existing narrow NVFP4 dialect exposes the packed weight, weight_scale, weight_scale_2 and input_scale separately for each role. These are physical tensor shapes, not invented unpacked values; tools without the F8_E4M3 dtype may not support those sidecars.

## Restoration identity

String metadata stores a fixed schema tag, the input's full SHA-256, and the original 64-byte v2 prefix plus original JSON manifest bytes encoded in Base64. Payload weights are **not** duplicated into metadata. To rebuild, the reader identifies tensor data by exact role rather than the current physical order. It refuses missing or extra dependencies, a changed shape/dtype/payload, a mismatched recorded archive digest, stripped metadata and ordinary checkpoints. It stages a new file, reopens it using the normal v2 verifier and checks the complete reconstructed digest before publishing. Unrelated metadata added by a reader is ignored. Exact serialization spaces and newlines of the original v2 manifest are preserved.

SHA checks are internal consistency checks, not publisher signatures or cross-model compatibility. A bare tensor file cannot be promoted to a verified checkpoint with this command. No inference or training runs. Limits: 128 MiB of input, 120 MiB of expert payload, bounded original MOEX manifest and standalone header, no network. Input and competing output files are never overwritten.

## Checked cases

The integrated Qt/C++ suite covers a three-role float archive, twelve-role synthetic narrow NVFP4 including every sidecar, changed bytes/identity, an unmarked standalone file, physical role reordering, cancellation, a late competing destination, cleanup and a copyable native receipt. The quantized fixture uses an indented original manifest to catch reconstruction that rewrites JSON.

[Trained BF16 evidence](QA-EXPERT-INTERCHANGE.json): two previously extracted IBM Granite experts (L0/E0 and L23/E31), six roles and 6,291,456 total payload bytes. The independent Node oracle decoded both file formats, compared every byte, rewrote physical order and reconstructed both complete original archives. A separately compiled [safetensors-cpp reader/writer](https://github.com/syoyo/safetensors-cpp/tree/af90b6c3006cdcecf8b7d7254f5f32d301728acc) loaded each standalone file, verified dimensions and offsets, and re-saved in its own serialization. Both re-saved files restored to the identical MOEX SHA-256. This third-party check covered BF16, not NVFP4. Actual Qt file choosers and receipts also completed the forward and return paths on L23/E31 at 125%. No model files or external headers are bundled.

To reproduce the independent comparator using a locally authorized archive:

    node tests/expert-interchange-oracle.mjs /path/to/weightlab-studio original.moex NEW_DIRECTORY

For the additional external C++ check, obtain safetensors.hh from the pinned link above (SHA-256 in the QA report), build tests/interchange-reference-reader.cpp using that header, run it with the exported BF16 file and a new output path, then use --bridge-expert and compare with the original archive. This third-party code is optional QA only.

Reopened interchange files display **STANDALONE EXPERT** rather than a checkpoint binding prompt. The inspector offers **Restore original .moex…** and leaves target checkpoint binding, editing and routing disabled. The label comes from header metadata; it is not a successful restoration or publisher authentication. The full-byte restore check is still required. Verified floating-point MOEX archives also offer a direct **Save standalone expert tensors…** action. Quantized capsules can be exchanged losslessly, but are not presented as eligible for the float-only Probe Lab.

For the [OLMoE archive-only profile](OLMOE-SHARD-EXPORT.md), restoring the original envelope also restores its export-only and non-renormalizing router declarations; no target edits become available.
