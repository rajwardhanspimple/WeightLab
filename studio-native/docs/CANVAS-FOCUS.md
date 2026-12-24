# Full atlas focus

The **Focus canvas** button or **Alt+5** temporarily maximizes the actual stored-model geometry, not a separate scene or a simulated graph. The inspector and hierarchy collapse; a compact selection trail and **Actions…** remain available, including Tensor Focus, the command palette and File scope.

Restore with the same shortcut or **Restore panels**. Original selection, filter, camera/orientation, view type and user-sized wide splitter are retained. In narrow layout the currently visible side panel is restored instead. The shortcut is owned by the window, not the changing button caption; this is necessary because Qt clears a button-owned shortcut when its text changes. Use Alt+5 even after closing a modal and resizing the window.

## Verification

The standard native self-test checks the actual focus state, expanded viewport, preserved stored geometry and restored splitter at ordinary and high DPI. The optional `tests/canvas-focus-key-witness.cpp` uses actual Qt key events after opening an actual local model, a native modal action and wide→narrow→wide resize, then verifies both Alt+5 directions again in narrow mode. Compile this witness using QtTest in addition to the four non-entry-point native translation units; the exact tested Linux application and source/gates are identified in the review receipt. No extra trained weight dependency is bundled.

See [architecture coverage](ARCHITECTURE-COVERAGE.md) for the observed file and workload scope. A 3D face represents stored tensor metadata/bytes, never invented connectivity or token traffic. No hardware rendering/FPS claim on a user's physical PC.
