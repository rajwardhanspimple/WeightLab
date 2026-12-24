# A portable derived expert, not a copied checkpoint slot

The Projection Bench can write its **cropped** coordinate operator as a new `.moex`. This is a new MOEX v3 profile. It does not rewrite a v2 expert, issue a target binding, replace a router or stage any checkpoint. The original source and receiver archives remain immutable.

1. Open a wider verified F32, F16 or BF16 **MOEX v2**. Ctrl+K → **Compare cross-width coordinate projections**. Select a verified receiver with exactly half the hidden and feed-forward widths.
2. Compare even vs odd at the same receiver coordinate. Choose the desired parity, scroll to **Save cropped expert…**, and select a new local `.moex` filename. The saved operator is the mint, first-K curve, not the full-width reference or the silver receiver. Receipts bind both reviewed archive file hashes.
3. Open the saved v3 file. It is identified as a **derived expert**. File opening validates its declared map, role shapes, offsets, stored digests and finite raw scalar words. Provenance is still a declaration until both originals are supplied for **Replay derived expert provenance**. Copy the JSON when the exact original-pair replay matches.
4. Ctrl+K → **Probe derived expert outputs** uses its three stored matrices alone. Use fixed diagnostic inputs or supply local JSON vectors as in the [Projection Bench](COORDINATE-PROJECTION.md). The signed chart shares a scale across all input vectors. Parent replay, router response, language quality and proof of useful skills are not part of this probe.

    weightlab-studio --export-projected-expert SOURCE.moex RECEIVER.moex even NEW.moex
    weightlab-studio --verify-projected-expert NEW.moex SOURCE.moex RECEIVER.moex
    weightlab-studio --probe-projected-expert NEW.moex [VECTORS.json]

## Interoperable format: weightlab.moex/3, stride2-prefix-swiglu/1

Integers in the preamble and scalar words in the payload are little-endian. The 64-byte preamble begins with four literal ASCII bytes `MOEX`, bytes 4–7 encode version 3 as uint32, bytes 8–11 encode manifest length as uint32, bytes 12–43 contain the SHA-256 digest of the exact UTF-8 JSON manifest bytes, and the remaining 20 bytes are zero. The compact manifest follows immediately, followed by three contiguous row-major chunks in order: gate.weight, up.weight, down.weight. Chunk offsets are relative to payload start, and the end of the third chunk is EOF. Digests detect inconsistent/corrupt bytes; they do not authenticate an owner or prove a common basis.

Source widths are 2H and 2F; receiver widths H and F. For parity p (0/1): gate/up [F,H] take the first F original rows and columns 2j+p. Down [H,F] takes source rows 2j+p and the first F columns. All three retain the original source dtype and **exact source words**. For input and output, the manifest hashes the sequence [p,2+p,…] encoded as uint32 little-endian. Its intermediate-index hash covers [0,…,F−1] in that encoding. Both parents are identified by whole-file and manifest digests, dimensions, dtype and original layer/slot. The receiver contributes its geometry, not coefficients or a claimed true coordinate alignment.

Replay regenerates the deterministic envelope and checks the complete original-pair file and every projected word. A consumer can evaluate the stored matrices as `down · (SiLU(gate · x) ⊙ (up · x))`. Capsule payload integrity, exact reproduction of a declared map, and *behavioral usefulness* are three different statements. V2-only export/staging, bridge and router workflows reject this new capability.

[Local trained-source check](QA-DERIVED-EXPERT.json): the independently parsed original OLMoE shard supplied layer 12, slot 0; the pinned Granite Instruct receiver archive identified layer 23, slot 31. Both artifacts contain 1,572,864 independently compared BF16 source words, and all 4,096 isolated diagnostic output coordinates per parity matched their ephemeral cropped branch. Raw weights and derived files are not bundled. See `tests/replay-derived-words.mjs` to validate your local copy.
