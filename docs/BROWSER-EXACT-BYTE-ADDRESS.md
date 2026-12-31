# Exact 3D byte editor physical coordinate and selected source precision

Addresses real #93. Previously selecting a rank-three physical outer1 row0 col0 (F32 value100) then entering Edit 3D silently called selectTensor again, reset physical outer/cell to0 and opened byte0/value1. The actual bit editor faithfully patched the byte it displayed, but this was not the user-selected physical address. A rendered editor also clamped unavailable coordinates to the last loaded byte. Neither behavior is acceptable.

## Physical address join

1. In Heatmap/Grid or a stored matrix coefficient link, choose the exact source tensor, outer matrix index, row and column.
2. Open the same tensor in 3D Model → **Edit 3D**. The physical coordinate remains active. A different tensor gets its own selection; opening the same one does not reset its prior outer/cell.
3. The native browser raw editor uses the declared effective dtype storage block:
   `flat = (outer × rows + row) × cols + col`;
   `block = floor(flat / elementsPerBlock)`;
   the full block begins at `block × bytesPerBlock`. All coordinates must be valid physical integers; the complete own block must be present. No nearest byte or adjacent scalar is substituted.
4. Scalar dtypes begin at the actual stored scalar word. Known quantized formats select the real physical code-containing byte (for packed high/low groups this byte may hold multiple coefficients or code parts). The display distinguishes the raw byte, a **representative shared block coefficient** and the originally selected exact physical cell. Selecting another actual byte maps to its representative outer,row,col. For a packed/shared code byte the original selected coefficient and representative can differ; raw bit edits affect exactly the bit chosen in that actual byte, and the decoded affected block is inspected separately.
5. Bit toggles, hex patch and slice navigation are explicit raw positions. Individual raw byte/bit clicks retain their precise byte even when the associated cell changes. Unknown cell/no complete block opens an unavailable view with original requested outer and loaded/declared bytes, without edit controls or silently selecting a neighbor. Return to the full model or explicitly hydrate/select a real available coordinate.

The editor shows available bytes, not all declared source bytes. Stored raw address calculation uses the current effective dtype. The existing browser edit journal and verified new-file export retain unchanged original inputs. Shared quant fields have shared effects; only supported explicit block geometries have coefficient-code mapping.

## Wide numeric source values versus preview

F64 and I32/U32 selected complete raw words are decoded exactly as binary64 Number; I64/U64 display exact signed/unsigned decimal from the original/current BigInt bytes. The selected source and original baseline readouts are separate even after a raw edit. Numeric operations implemented through the existing Float32 cache (bulk/direct float/requantization for wide types) are refused rather than silently round a wide stored value. Exact raw bits/bytes remain available. The matrix connectivity lens retains exact selected labels even when normalized GPU colors have finite visual projection limits; other scalar preview statistics remain explicitly marked Float32 projections, not evidence of source nonfinite or exact integer identity. Wide-source preview overflow does not establish original F64 infinity; actual complete edited F64 raw words determine finite-source export gating.

## Actual source controls and repeatability

Original authored rank3 F32 tensor [2,2,2], values [1,2,3,4,100,200,300,400], selected outer1 row0 col0 began at relative byte16, not byte0. Actual browser raw bit b7 toggled that byte 00→80; verified independent full exported file changed only byte16 and intended scalar 100→100.0009765625; all other seven values and original file unchanged. Actual sparse-source missing position [1024,2048] is refused, shows original loaded prefix versus declared bytes, and returning preserves the requested coordinate.

An independently authored rank3 Q4_0 exact packed control tests a selected upper-nibble coefficient that shares its byte with a different lower-nibble coefficient; correct exact address is B24 for outer1 col20, not adjacent block or low-lane scalar. The actual editor must expose both physical selection and representative status. Direct raw bits are the authority. Wide F64/64-bit integer tests use actual raw words, not a Float32 preview; exact full-file comparison is separate from sample-only UI descriptions.

```sh
node --import tsx --test tests/browser/storage/editorAddress.test.ts tests/browser/storage/matrixEvidence.test.ts tests/browser/storage/storedMatrixConnectivity.test.ts
npm run typecheck
npm test
npm run build
npm run check-bundle
```

[Exact QA](QA-BROWSER-EXACT-BYTE-ADDRESS.json) records independent actual source file hashes, changed physical byte intervals, unavailable-source refusal and scope. No training or generalized foreign expert compatibility. No claim that all arbitrary packed bitfields, model formats or physical user hardware are universally verified.
