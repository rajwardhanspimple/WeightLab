# Expert Orbit: physical expert architecture

Open a single trusted, bound SafeTensors checkpoint, then choose **Explore bound expert orbit…** in the inspector or Ctrl+K. The operation is read-only and rechecks the complete file SHA-256, the original header and the supported operator layout. The built-in pinned IBM Granite Instruct binding also works. A header-only index, an ordinary unfixed filename, a standalone expert capsule or an unrelated binding cannot supply an expert bank.

Each angular sector is one actual stored expert ID in the bound layer. Inner, middle and outer tracks are gate, up and down. Equal area is a display convention, **not router traffic**, learned importance, activation, execution order or tensor size. Up to twelve slots appear per bank, in zero-based order. Holes in the final bank mean no slot; they are not synthesized experts. The active projection is raised and outlined. Numbers identify slots and retain the selected projection.

Click a projection, use the slot/role controls, or Tab to the atlas and use Left/Right for slot, Up/Down for role. Drag to orbit; Reset restores its initial camera. **Copy selected slice** keeps the view open and gives the source tensor, its full physical shape, the logical slice shape, dtype and absolute half-open file interval. Narrow twelve-role quantized bindings additionally let you choose the packed weight or each original scale sidecar. **Show source tensor** (Enter on the plate) returns to the selected physical tensor in the native hierarchy and isolated Layer view. For fused storage, several distinct slot/role slices correctly take you back to the same stored descriptor.

The copied router row is its physical byte interval, not an observed routing probability. Exported archives and numerical evaluation are unchanged. Experimental or ambiguous MLP layouts are refused; no generic model graph is inferred from names. Supported: the existing strict split or stacked SwiGLU binding and the explicit Granite fused gate-first layout. One validation enumerates the entire bank, rather than rescanning every descriptor separately per slot.

## Independent verification

[Recorded matrix](QA-EXPERT-ORBIT.json): five layouts/layers, **576 expert intervals and 105 router rows** from a separate SafeTensors header oracle. This includes both L0 and L23 of the real original publisher-hash-verified Granite Instruct checkpoint (32 slots each); all six 1 MiB endpoint chunks also match the existing archived trained experts byte-for-byte. The 29-slot twelve-role NVFP4 bank is deliberately authored synthetic data with nontrivial sidecar ordering, not a trained quantized model. The native pointer witness walks the real paint-hit surface for every displayed gate/up/down band (96 on the Granite bank, 87 on the quantized control), checks source navigation, orbit/reset and masked input at 125% scale. No trained weights or screenshots are shipped.

    weightlab-studio --expert-orbit CHECKPOINT.safetensors BINDING.json
    node tests/expert-orbit-oracle.mjs APP FIXTURES_DIR PINNED_GRANITE TRAINED_BINDINGS NEW_QA_DIR

Optional compact Qt replay: compile tests/expert-orbit-witness.cpp with the application's native source objects except main; pass the model, binding, and a new empty evidence directory. Atlas counts and intervals describe this binding at verification time, not arbitrary model acceptance.
