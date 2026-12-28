# First inspection: no pretrained model needed

Complete one local, read-only inspection using WeightLab's small synthetic test fixture. This walkthrough is about what a stored tensor's evidence means, not modifying weights, running inference, or measuring model quality. Use whichever application you already have running.

## 1. Get the same input

Download the raw file from the [pinned synthetic `small.safetensors` fixture](https://github.com/rajwardhanspimple/WeightLab/blob/1ec3a0e1d40e0ecbb01b5b884b9b284a5a9520db/studio-native/tests/fixtures/checkpoint-format/small.safetensors) using GitHub's download control. It is a 5,600-byte test file in the Preview 2 source revision, not a trained checkpoint. Use this file for both applications so the input is the same; don't assume a different bundled sample is identical.

- **Native Studio:** use the [public preview and installation guide](../studio-native/docs/INSTALLING.md), including package checksums and platform limits.
- **Browser workbench:** use the [local browser guide](BROWSER-WORKBENCH.md#start-locally). If you only want a no-install preview, the [standalone offline demo](weight-microscope.html?raw=true) illustrates a different synthetic matrix.

Keep the downloaded fixture unchanged. No pretrained-model download, account sign-in inside the workbench, or GPU benchmark is needed for this inspection.

## 2. Inspect one actual tensor

**Native Studio**

1. From the welcome workspace choose **Open local model**, or use the open-checkpoint action, and select the downloaded file.
2. Select a named tensor in the hierarchy or Layer view. Open **File scope** to see the file's representation and limitations.
3. Use **Focus tensor** (Alt+4). Read the full stored name, shape, dtype and source byte interval. The byte interval is half-open: `[start, end)`. **Copy provenance** records the full name and integer byte positions. The specimen's visible axis lengths are not literal element counts.

**Browser workbench**

1. Choose **Open model**, open the same file and switch to **Advanced studio**.
2. Select a layer plate or tensor, then a specific named tensor. In the inspector, record the descriptor's name, shape and dtype; consult the displayed source/availability labels. In a view showing an aggregate or a sampled prefix, treat it as such, rather than as a full tensor.
3. For a single-file SafeTensors map, distinguish its declared file-relative positions from shown/loaded bytes. The segment map is schematic, not proportional to the physical file. Do not infer a missing value from an empty glyph or label.

Leave edits, staging and export unused. If you try both applications, match the actual descriptor by its full name, shape and dtype, not by its screen position. Compare offsets only when both readouts identify the same source and address convention.

## 3. Know what your inspection proves

| What you saw | What it means |
| --- | --- |
| Full stored name, dtype and shape | The descriptor recorded in the opened file. |
| Byte interval or raw prefix | Storage provenance or the explicitly available portion; not a prediction or learned feature. |
| Layer blocks, glyphs or sampled view | A visualization of stored structure or sampled display data. It is not a runtime execution trace. |
| Unknown or unavailable values | Insufficient evidence, not zero-valued weights. |

A completed inspection means you successfully opened the fixture, selected a named descriptor, recorded its metadata, and could tell the difference between stored and unavailable or derived evidence. This guide does not certify the current GUI or public installer on your machine.

## 4. Record the result (optional)

If you choose to report a problem or share feedback, record:

- Exact released version or source commit, operating system/architecture, native or browser entry.
- Input: this pinned `small.safetensors` fixture.
- Observed tensor name, shape, dtype and reported address/availability label.
- Expected behavior, actual behavior, and the first step that failed. Record whether keyboard-only use worked if you tried it.

Link to the pinned synthetic fixture rather than uploading a copy, and share only non-sensitive diagnostics. Do not upload your own checkpoint, personal paths, tokens, private screenshots or training data. See [contributor guidance](../CONTRIBUTING.md) for reporting a focused reproducible issue; you do not need to report a successful inspection publicly.

Next: [native file scope](../studio-native/docs/FILE-SCOPE.md), [native tensor focus](../studio-native/docs/TENSOR-FOCUS.md), [browser physical coverage and byte provenance](BROWSER-PHYSICAL-COVERAGE.md), and the [documentation index](README.md).
