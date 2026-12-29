# Integrated browser workbench

The active browser source is at repository root, drawn from the more recent uploaded W8SMITH2- snapshot. Its original 99 TypeScript/TSX/CSS source files and every original WeightSmith runtime export are accounted for in [the file audit](FILE-INTEGRATION-MAP.json). The older original folder is not the current browser entry point. Native Studio is a separate C++ executable; it is not running browser JavaScript and the root local server does not control the native process.

## First steps in Explore

[Open WeightLab](https://rajwardhanspimple.github.io/WeightLab/WeightLab.html) to start with the built-in [Qwen2.5-0.5B excerpt](QWEN.md). Each square is a number in a group called a tensor. Select a square to see its value. Purple means negative, green means positive, and the darkest cells are near zero. **Numbers** shows nearby values. Use the arrow keys to move one square at a time.

1. Pick **Attention key** under **Layer 0**. On small screens, open **Tensors** first.
2. Choose **Edit value**, enter `-0.5`, check the rounded value and choose **Apply**. **Undo** reverses the edit. Edits stay in memory until you close or replace the model.
3. Choose **Export copy**, **Check copy**, then **Save copy**. Keep the original. The checks cover file integrity. Test the model separately to see how your change affects it.
4. Use **Open model** or drop a local file onto Explore. For a split SafeTensors model, select its parts and index together.

Explore supports single-value edits on fully available, writable F32, F16 and BF16 tensors. Choose **Advanced studio** for specialized formats, 3D views and additional editing tools. Choose **← Explore** to return with the same model and applied changes.

## Find and review a weight

Choose **Go to** beside **Selected weight**. Enter a row and column, plus the slice if the tensor has several matrices. The ranges start at zero. For example, row 63 is the last row of a 64-row tensor. The heatmap or number grid moves to the right page, and the arrow keys continue from there.

- After a change, choose the **edit count** beside Undo. **Edit history** lists the newest action first. Individual float edits show the previous value and the new value the file can store after rounding. Choose one to revisit its location and see the current value. This leaves your work untouched.
- **Undo** reverses the latest action across the whole model. **Redo** reapplies it. Operations such as bulk changes have a summary in the list.
- **Restore original** puts back just the selected number and adds an undoable edit. It appears for a changed, editable weight with a known finite original in the same precision. Other edits stay in place. Amber corners on the grid mark values that still differ from the original.
- The count tracks actions, so editing a weight twice counts twice. The history stays in this session. Exporting a copy saves the resulting model. Reopening it starts a new history.

For F64 and 32-bit or 64-bit integers, the selected value, hover label and **Numbers** grid read the stored bytes. Colors and summary statistics use a 32-bit floating-point preview, so very large, small or closely spaced values may look alike. These tensors remain read-only in Explore.

## Single-file browser app

After installing dependencies, run `bun run build:offline`. Open `dist/WeightLab.html` in a modern desktop browser. This file includes the sample and runs without a server. The normal web build replaces `dist`, so copy the HTML file elsewhere if you want to keep it.

Developers with Python Playwright and Chromium can run `python scripts/check-explore.py` after the offline build to test sample editing, mobile reopen, multi-slice navigation, undo, redo, restoration and exported bytes.

## Start locally

Install Node.js 22.12 or newer (the integration QA pins 24.24.0) and Bun 1.5.0. Run `bun install --frozen-lockfile --ignore-scripts`, `bun run lint`, `bun run test`, `bun run build`, `bun run check-bundle`, `bun run dev`. Visit http://127.0.0.1:3000. For production use `NODE_ENV=production` and `bun run start` after the build (set environment variable in your shell). The server binds loopback, rejects nonmatching Host/Origin and cross-site requests, and uses local system fonts. Development middleware disables Vite's separate HMR WebSocket listener; refresh the local browser after edits. No remote service is needed for local file use or synthetic verification.

The source retains six original workspaces (Studio, MoE3D, Gradients, Ablation, Diff & Merge, Metadata & Ledger), seven original lenses (model, neuron, heightmap, DAG, heatmap, distribution, grid), original 3D geometry and byte layouts, copy-on-write edits, formats, export, profile/strategy and developed additional research panels. See [technical reference](../REFERENCE.md) and [actual code](../src/). Root commands, all source tests and bundle budget run on the canonical active implementation, not generated historical dist.

Historical [Development](history/weightsmith-browser/Development.md), [Progress](history/weightsmith-browser/Progress.md), [architecture conventions](history/weightsmith-browser/MoE_Arch_Standardization.md), [CONTEXT sections](history/weightsmith-browser/CONTEXT.md) and [known bugs](history/weightsmith-browser/BUGS.md) retain original author content. Treat claims contained in them as historical, not current verified performance, model identity or accuracy. [Original weightsmith/](../weightsmith/) remains frozen and independently built/tested for reproducibility.

## Native file handoff

Use either the native executable directly or run the optional root conveniences `bun run native:configure`, `bun run native:build`, `bun run native:launch` once CMake, Qt and a compiler are installed. The **Native Studio** button in Advanced studio opens local file hand-off guidance, not a shell, embedded webview, or socket to the native program. The native Studio File Scope makes its supported read/write contract explicit.

1. In the browser open a complete supported local SafeTensors file; make the intended copy-on-write edits. Use Export & Verify → SafeTensors and save a *new* file. Do not replace the original.
2. In native Studio open that saved file, select the matching tensor and exact descriptor/values. Native editing still requires its own explicit supported binding and witnesses. Native never treats the browser's file as general model quality evidence.
3. For supported materialized local SafeTensors shard sets, native can write a new single-file checkpoint which the browser can parse. Exact shape/dtype/payload identities matter, not equal header serialization or provenance inferred from a name.
4. Browser MOEX header v1 and native MOEX v2–v6 are deliberately different versioned contracts. The [read-only format and compatibility reference](MOEX-CONTRACT-REFERENCE.md) describes the documented representation boundaries, without reading archives or enabling transfer. Each rejects unknown formats instead of silent conversion. A native v2 source-bound operation requires a verified native binding; a browser v1 is not a compatible target or full model.

Actual automated cross-entry witness: `bun run verify:exchange NATIVE_CONSOLE_EXECUTABLE SYNTHETIC_FIXTURE_DIRECTORY`. It creates only tiny synthetic SafeTensors, performs an actual browser edit/export and native exact-value read, performs an actual native materialize-new-file operation and browser readback, proves both original shard files unchanged and the unsupported v1/v2 format boundary rejected. No weights downloaded or training. See [native guide](../studio-native/docs/COMMANDS.md) for other operations.

## Optional live source

Default `WEIGHTLAB_ENABLE_HF=0`: all Hugging Face model/status/slice endpoints refuse before network requests. If you deliberately want remote SafeTensors range reads, set `WEIGHTLAB_ENABLE_HF=1` locally and restart the loopback server. An optional `HF_TOKEN` environment value is handled only server-side for the official Hub origin; credentials are never forwarded to CDN redirects, displayed, committed, or bundled. Redirects are restricted to HTTPS official Hub/CDN domains. API responses use private no-store caching. Do not expose this local server to the network.

The reader resolves the official repository's immutable commit SHA once per server session, includes that revision in the displayed source identity and slice requests, requires strict HTTP 206 Content-Range with exact total/length, caps headers, metadata and payload ranges, checks shape/dtype/byte extent at actual slice time, and rejects stale revision/cross-source/template mismatch. Indexed and representative template layouts remain provisional; exact individual descriptors and raw ranges do not establish an authenticated full checkpoint. Generic U8 stays raw unless an explicit recognized ModelOpt NVFP4 profile and verified sidecar geometry support the declared encoding. Complete runnable model export from partial live catalogs is deliberately refused; materialize and open the complete local file. Eligible isolated archive bytes remain a separate supported operation. Actual remote publisher runtime is not tested by the offline mocked HTTP controls.

## Historical and corrected overlap

Two older test assertions required misleading behavior: fabricated unhydrated synapses and artificial fixed gain from the legacy probe's extra architecture-dependent multiplier. The newer original upload keeps the real geometry/connection data when hydrated and computes finite measured probe bands without that arbitrary gain. Original untouched tests remain visible and runnable in the preserved source; the current workbench uses independently tested corrected assertions. See [collision decisions](FULL-INTEGRATION.md).

User-selected explicit tensor/gradient arithmetic is an offline analytical/editing tool, not automatic training. Synthetic demo checkpoints, heuristic estimates, caller BYOT telemetry and true source payloads must remain distinct. Model-quality or learned hidden-basis claims require separate experiments.
