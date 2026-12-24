# Exact framed metadata and guarded checkpoint saving

Fixes the real browser GGUF export defect #85. The previous decoder removed literal U+FEFF at the start of each length-delimited string, silently changing tokenizer token 30143 in a real publisher Q4_0 file even though tensor verification passed. The same issue affected protobuf strings in ONNX; unsupported unsafe signed 64-bit metadata was also rounded before export. These are data-integrity corrections, not training or improved model quality.

## Exact contracts

- GGUF length-delimited UTF-8 and ONNX parsed protobuf string values treat U+FEFF as content, preserve distinct names/graph values, and refuse malformed UTF-8. Unpaired UTF-16 surrogate strings are refused rather than inserted as replacement bytes. SafeTensors header JSON and NPY framing are not treated as individual GGUF/ONNX strings.
- Every unchanged little-endian GGUF metadata value retains its original wire bytes, including array elements, tokenizer string bytes, signed zero and original noncanonical IEEE NaN payloads. Type IDs and array element type IDs are retained. Unsafe signed or unsigned integer fields are represented as exact decimal strings and encoded with checked BigInt; edit UI validates exact decimal range and rejects overflow rather than rounding. Intended Float32 edits are compared after typed rounding; finite overflow refuses. Invalid nested arrays, duplicate metadata keys and ambiguous ONNX reserved/custom property collisions refuse explicitly. Big-endian GGUF remains read-only, not a supported writable conversion.
- Same-format GGUF verification now compares the entire intended typed metadata set, all unchanged available original wire frames (not merely sampled tensor SHA), additions, changes, deletions and unexpected keys. Both in-memory and header-only streaming verification invoke the guard. Where an original wire frame does not exist, the report expressly distinguishes typed comparison. Streaming tensor checks remain bounded head/tail sampling and report skipped tensors; this is not a hidden full-file tensor checksum claim.
- ONNX preserves literal framed parsed metadata, exact model_version signed int64, original raw declared graph nodes and retained graph/model fields; same-format Verify checks the intended supported metadata and original declared graph frame checksums. Unsupported ambiguous names are refused. The inherited browser editor is not a complete ONNX interchange engine for arbitrary external initializers or graph rewrites.
- Failed Verify cannot Save. Build clears any previous artifact and changes to the target format/nonfinite override invalidate it. Explicit nonfinite authorization remains the separate existing weight-value guard; a different failed invariant is never overridden by it.

## Actual publisher control and reproduction

Pinned original [llama.cpp TinyStories Q4_0](https://huggingface.co/ggml-org/models/tree/def3e2dd70df35ecbf6403ea347de4c5977220c1), `stories15M-q4_0.gguf`, whole original SHA256 `6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04`, 19,077,344 bytes. The local authorized original was not committed; CI uses tiny independently authored tests. The following optional command calculates the exact edit in memory only, checks the entire expected file and streaming output independently against the original byte positions, and prints receipt fields:

```sh
node --import tsx scripts/verify-framed-metadata.ts LOCAL_PINNED_TINYSTORIES_GGUF
```

Actual direct and independent Chromium UI results: both new exports are precisely the original full file except one intentional low nibble at absolute offset 15,704,290, `0x9c → 0x9d`, high nibble 9 unchanged, resulting SHA256 `cfa57327955650d11bb835af86e1bb4f60d12d501c3b9922093761d287edf9de`. All 20 metadata entries / 96,017 metadata values and all 56 non-target tensors preserved, 57 descriptors and 18,350,208 stored tensor bytes compared by the independent parser. Native Qt inspector reopened the result. The original publisher file hash was unchanged. The prior corrupted output was rejected by both Verify paths explicitly on `tokenizer.ggml.tokens`.

Browser actual UI also rejected a signed overflow edit, then correctly changed unsafe int64 +9007199254740993 to +9007199254740995 with the other source metadata unchanged and verified export. Actual ONNX required IR version deletion failed Verify, with no Save action. See [exact scoped QA](QA-BROWSER-FRAMED-METADATA.json). There is no general inference, editing accuracy percentage, model interchange compatibility, or physical user-PC claim.

The canonical `BUG-013` test previously required a NaN input to UINT64 to become zero silently. This invalid-input expectation is now explicitly a refusal, while all original positive integer/float64 type assertions remain. Original historical source/test snapshots stay byte-identical.
