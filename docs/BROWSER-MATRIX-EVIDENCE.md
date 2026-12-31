# Live matrix and portable WMAP evidence
Addresses issue #90: missing source rows previously appeared as zeros in 2D heatmap, numeric grid, inspector and 3D pooled terrain. More seriously, recording a nonempty hydrated prefix silently wrote unobserved positions as zeros in a portable .wmap. Rank >2 snapshots pooled only outer0 while reporting whole-tensor counts without stating the tile's scope. These are data integrity failures, not color preferences.

## Use the local source or a derived pattern, and know which one is open

| View | Display unit | Availability rule |
|---|---|---|
| Heatmap | Exact selected row/column and outer matrix index; bounded raster up to 2048×2048 when dimensions exceed it | The pointer reads the real coordinate; grey means unhydrated, pink nonfinite, ordinary palette only finite own values. The HUD states loaded/declared positions. |
| Grid and source inspector | Own decoded cell (original matrix axis and outer index) | Unavailable is not zero. Double-click only loaded editable cells. Raw bytes/bit inspector stays the authoritative stored-word view. |
| Heightmap | Pooled mean for the chosen physical outer slice | Grey unavailable, pink no finite value, amber partial/marked. Hover shows observed, finite and expected physical coefficient counts; no fake zero is reported. Stored terrain is not activation. |
| Reopened WMAP | Actual recorded tile row/column, not original matrix cell | Heatmap, Grid and Heightmap show the derived tile dimensions. Tile inspector gives recorded mean, absolute peak and SD; no raw coefficients or editing authority. Old scopes remain declared unknown. |

Large matrix raster is a bounded nearest-coordinate preview, never a claim every raster pixel equals an exact original coefficient. Pointer coordinates remain exact. Matrix-visibility coverage is separate from original bytes and numerical model behavior.

## Read-only grid selection

A read-only source or a derived WMAP tile uses a selection-only native button for each rendered cell, with a visible focus outline, selected-state announcement and explicit coordinate label. The source label includes the selected outer matrix, row and column; a derived WMAP label is a tile coordinate and its mean preview, not a source scalar. Unavailable and nonfinite previews remain distinct from zero. The header retains the displayed selection and source availability or declared WMAP pattern scope. Tab reaches rendered cells and the native button's Enter/Space activation selects the displayed coordinate, without providing a numeric edit action. Unrendered cells remain outside the virtual window; the existing separate coordinate inspector remains available.

This is a bounded read-only presentation/accessibility correction. The original writable cell handlers, edit controls, underlying evidence/byte addressing and writer/validator/export paths are unchanged. [Static rendering regressions](../tests/browser/interface/readonlyNumericGrid.test.ts) use authored metadata/preview fixtures only; they do not invoke model/file operations or test actual live browser keyboard interaction. The historical data-integrity receipts below remain separate from this new static review.
 
## Record a new portable pattern

Open a supported local checkpoint → **Export / Verify** → **.wmap Recorder** → 32/64/128 resolution → **Record**. Save or reopen only the completed artifact. The export tab remains stable while original source bytes are read. A failed record clears the previous artifact and retains its real error; it does not leave a prior successful download that could be mistaken for the new result.

- If own currently resolved scalar values cover the entire declared tensor, pool those values. Ordinary changed precision is recorded with the effective dtype. 
- If the current live view is only an unedited prefix, use a complete bounded original source read (maximum 16 Mi scalar values / 128 MiB original range). Require the exact original byte length, exact decoded scalar count and all currently observed original values identical before accepting the read.
- Refuse incomplete edited prefixes, unresolved composed expert/layer changes, missing full original source, raw-only/unverified packed U8, nonfinite channels and unsupported/incomplete large sources. Materialize a verified current checkpoint in a new file and reopen it first if needed. Do not create a misleading partial complete-pattern artifact.
- Pool all original outer slices, each contributing the same row/column bins; every position belongs to one bin. Each tile is the finite abs-maximum, arithmetic mean and population standard deviation across the declared full outer aggregate. A fresh complete-pattern record refuses nonfinite data rather than silently replacing it. Existing sample-prefix or legacy records are not promoted to a new complete claim by re-export.

The wire remains WMAP v1: 32-byte header, payload SHA-256 prefix, JSON manifest and three Float32 channels per tile. New optional per-tensor `pattern_scope` identifies `complete-all-outer`, `sample-prefix`, `unavailable` or `legacy-unknown`. Older archives remain readable, with absent scope labeled legacy-unknown. An imported declared-complete record is checked for consistent declared count, shape and finite channels but is still a **derived, self-described snapshot**; no original checkpoint is reconstructed or independently authenticated merely by reopening. No runnable weights, training, model-level inference or quality claim.

## Independent actual checks

The authored original F32 [2049,4096] sparse local source contains 8,392,704 positions (33,570,816 raw bytes). Its live hydration is only 1,048,576 positions. Actual browser hover at physical [1024,2048] correctly shows Unavailable instead of 0 even though original raw source is 123.5. Actual Record32 reads the complete original and the independently reopened 1,024 tiles/3,072 Float32 channels match the analytical oracle exactly, including tile [16,16] mean 61.75, peak 123.5, SD 61.75. Full count and 8,376,319 exact zeros are retained.

Separate actual rank3 [2,2,2] source, outer0 [1,2,3,4], outer1 [100,200,300,400], produced all-outer means [50.5,101,151.5,202], peaks [100,200,300,400], SD [49.5,99,148.5,198] and full count8. All eight actual original outer/cell raw positions, four derived tile pointers, noneditable Grid and scoped Heightmap were verified independently; derived tile coordinates no longer masquerade as the original matrix. Exact current no-training QA and other storage architecture checks remain scoped, not universal accuracy: Neurons inferred connectivity and separate 3D byte-editor coordinate claims require independent specific checks.

## Developer controls

```sh
node --import tsx --test tests/browser/storage/matrixEvidence.test.ts tests/browser/storage/physicalCoverage.test.ts
npm run typecheck
npm test
npm run build
npm run check-bundle
```

All prior archive sources preserved. No weights included. See [QA](QA-BROWSER-MATRIX-EVIDENCE.json).

A corrective entry-path review found that the original scalar block inspector attempted to decode an empty slice after clicking an unavailable position. The final source checks the exact outer, row, column, dtype block interval and own loaded length before constructing any DataView or editing journal entry. Absent scalar blocks and incomplete quantized blocks have no inspection. Actual large-matrix center click no longer crashes: workspace stays visible, raw block unavailable, Float edit disabled. Returning to loaded [0,0], editing 1→2 then requesting a complete snapshot of that incomplete edited window correctly refuses with no Download or changed original. For a shared block, the complete original physical block is required; invalid coordinates never clamp to a neighboring byte.

Wire compatibility correction: explicit little-endian channel framing reads and writes the same genuine WMAP payload values, including deliberately unaligned Uint8Array/Node Buffer views. Independent direct reopen of both actual prior artifacts and actual current rank-three browser record/reopen passed. Final full canonical suite 268/268, zero skipped.
