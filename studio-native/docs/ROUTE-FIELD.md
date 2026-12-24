# Measured Route Field

**Where:** in [Original token score](WHOLE-TOKEN-SCORE.md) or [Four token conditions](TOKEN-CONDITIONS.md), choose **3D route field** after a completed run. This is not an architecture guessed from tensor names. It shows the eight ordered expert selections the numerical forward pass recorded for each input position and each of the 24 decoder layers. The separately scored next ID is the target, not the position that produced these router decisions.

## Read the design

Choose a position and condition. A bank shows up to six adjacent layers by eight expert slots. **E** runs along the expert axis, **L** along the layer axis. Height encodes the selected condition’s ordinal rank: 1 is tallest; unselected slots stay on the floor. Retained slots are blue, newly entered ones teal, and a slot that dropped out is indicated by an amber floor. The gold outline is the selection. Some edge labels are omitted where they would overlap; the exact layer and slot controls and full table do not omit identities.

The fixed-scale rank glyphs are not weights, router probabilities, activations or connections between layers. An expert ID is local to its layer: slot 7 at layer 2 and slot 7 at layer 3 are different experts. Original-only mode has no comparison condition. The copied-identity condition is required to agree with the original ordered ranks.

- Drag to orbit. Click a painted tile or bar surface to select it. **R** or **Fit** restores the initial camera. Empty space and the caption/legend cannot select a hidden face.
- Left/Right move the expert selection and Up/Down the layer, crossing banks. Page Up/Down jump six layers. Use the labeled bank buttons or numeric fields for exact access. Occlusion can hide a cell at one angle; **Table** provides every one of the 48 entries, even when hidden in 3D.
- **Next change** jumps to a real difference in membership or rank for the chosen condition and position. It is disabled when every ordered selection agrees. The selected record and table state remain synchronized.
- **Copy selected route** includes input position and ID, next-target ID, layer/slot, nullable original/current rank, complete ordered top-eight lists and the interpretation boundary. Absence is null, not a measured zero probability.

## Verification boundaries

Native synthetic tests exercise 6,144 rank/absence comparisons, malformed duplicate rejection, real bank navigation, cross-bank keyboard selection, table pointer selection and exact Copy. Optional `tests/route-field-witness.cpp` opened the **actual numerical result dialogs** using exported real-model test receipts, then opened their working 3D actions. On the four-condition/two-target trained run, all 6,144 table cells matched the original ordered source lists and 47 of 48 visible-bank cells were individually reached across two camera angles. On the original four-target run those numbers were 3,072 and 48/48. Across both: 95 unique pointer/copy verifications, no offscreen or caption picks counted, and every bank remained available in the table. Tested at 125% and 150% in a native offscreen window, including a 533×400 logical work area, not a physical GPU or real-monitor benchmark. Only the explicit input traces are measured, not an arbitrary full model or token corpus.

The exact rank table adapts its expert bank to four slots in very short high-DPI work areas (otherwise eight). Columns have a measured minimum width for the entire rank pair, including —→—, and can scroll horizontally if needed. The selected cell is brought into view with a complete accessible value and tooltip. Paging preserves the exact same layer/slot and all 32 expert IDs; the 3D field represents the unchanged measured data. Opening a measured route field preserves the active target position and displayed condition from the actual four-condition result.
