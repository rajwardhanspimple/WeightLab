# Linked atlas: one checkpoint, two layouts

In an open checkpoint, use **Ctrl+K → Compare linked layouts**. A side-by-side board shows the same stored role groups in stacked and exploded arrangements. Pick a slab in either view or select an exact scoped group above it; both update together. The detail line and **Copy comparison** report tensor count, storage and actual roles for that selected group. Encoder and decoder groups with the same ordinal remain distinct. Where an atlas groups more than 128 scopes into bounded slabs, a slab click chooses its first scope; the selector still reaches every exact scope.

Drag either camera, scroll to zoom, use the arrow keys to turn, or choose **Fit both**. The two views share yaw, pitch and relative zoom, but each layout fits its own projected bounds **before** applying that zoom. Screen area is not a storage measurement. On a narrow or short dialog use the **Stack/Exploded selector** rather than squinting at two compressed renderings. Switching views and resizing does not reset the camera or selection; closing restores the unchanged underlying workspace. No model parameters are read for inference, trained or altered.

## Actual comparisons

The native QA opened the real action through the command picker on three checkpoints. T5-Small showed 38 role tiles in each layout across 13 scoped groups; Granite Base and Granite Instruct showed 98 in each across 25 groups. Each grouped count and byte total was independently rebuilt from constituent descriptors, every selector record matched, and both painted viewports accepted a visible slab pick. Actual pointer dragging changed both yaw and pitch; scrolling the opposite pane changed the same zoom. Header clicks did not select data. Switching compact→wide retained the exact group and camera.

After the same drag and zoom in a 1,200×590 logical comparison, snapshot projected widths were 175.57→392.72 pixels for T5 and 122.64→529.03 for each Granite layout (Stack→Exploded). That measures separation in these snapshots, not rendering speed or GPU use. Tests include three native Qt scale factors; the archived screenshots are private and are not a physical-monitor assessment.

## Dead-code and entry-point audit

[Machine-readable results](QA-NATIVE-REACHABILITY.json) cover the complete linked-atlas #53 native source snapshot. Rerun the audit on later versions; these archived counts are not live. The five CMake translation units reached all 94 native source files through 113 literal include edges. The audit verified the native Windows GUI target still shares the console target’s application objects and found all 21 directly dispatched CLI flags in the documentation. Standalone QA witnesses are not the application entry point.

On Linux with GCC 14.2 at -O0, explicit function/data sections and GNU link garbage collection, 2,181 mangled function sections were discarded across objects, representing 1,408 distinct names. **All 1,408 had a definition retained in the linked executable.** These are not 2,181 dead methods. The build showed no project ‘unused function/variable/parameter’ diagnostics at the audited warning level. The atlas footprint accessor is exercised by the native tests and real comparative witness and was retained. No product code was removed solely on a search heuristic. This is not proof every runtime branch executes; virtual overrides, Windows-only launcher behavior and unused inline definitions require separate review.

Repeat the source inventory with:

    node tests/native-reachability.mjs

For an independent GNU link audit, compile all five native CMake object sources with the same Qt headers and -O0 -g0 -ffunction-sections -fdata-sections. Link them with Qt Core/Gui/Widgets, **-Wl,--gc-sections,--print-gc-sections**, capturing linker stderr and retaining the unstripped executable. Then run:

    node tests/native-reachability.mjs LINKER-STDERR.log UNSTRIPPED-EXECUTABLE

No automated removal, metadata upload, network access or project-code rewrite is performed by the audit.
