# WeightLab

**[Open WeightLab](https://rajwardhanspimple.github.io/WeightLab/WeightLab.html)** · [Try the interactive demo](https://rajwardhanspimple.github.io/WeightLab/) · [Desktop downloads](https://github.com/rajwardhanspimple/WeightLab/releases) · [Give feedback](https://github.com/rajwardhanspimple/WeightLab/issues/212)

See the numbers inside an AI model. Pick a weight, change its value and save a separate copy. Start with [12,288 trained BF16 weights from Qwen2.5-0.5B](docs/QWEN.md). The excerpt contains the first 64 rows and columns of three attention matrices. No installation, account or GPU required.

[![WeightLab showing colorful layers of model weights and the selected value](docs/weightlab-demo.png)](https://rajwardhanspimple.github.io/WeightLab/)

## Make your first edit

1. [Open the Qwen excerpt](https://rajwardhanspimple.github.io/WeightLab/WeightLab.html). Each square is a weight. Choose **Numbers** to read the values around it.
2. Pick a square and choose **Edit value**. Enter `-0.5`, check how it rounds and choose **Apply**. Select the edit count to revisit the weight. **Restore original** puts just that one value back.
3. Choose **Export copy → Check copy → Save copy**. Reopen the saved file to see the result. Keep the original. File checks cannot predict how a model will perform.

**Have three minutes?** [Try the independent test and tell us where you got stuck.](https://github.com/rajwardhanspimple/WeightLab/issues/212)

## Open your own file

Use **Open model** for SafeTensors, GGUF, ONNX or NumPy. For a split SafeTensors model, select its parts and index together. Explore edits fully loaded, writable F32, F16 and BF16 tensors. Use **Advanced studio** for binary inspection, 3D views and more formats.

The hosted browser app processes local files on your device. Closing the tab clears unsaved edits. To work offline, choose **Download offline** on the [home page](https://rajwardhanspimple.github.io/WeightLab/) and open the HTML file in a desktop browser.

## Choose your setup

- [Check factuality](docs/WEIGHT-SPACE.md) shows which changes helped or hurt on held-out questions. Open **Check factuality** to inspect a real Qwen trial.
- [Find an expert](docs/EXPERT-MAP.md) in **Translate expert → Expert map**. Compare which slots the router selects for different subjects and token patterns.
- [Neural experiments across 24 capabilities](docs/NEURAL-ENGINES.md) explains the controls, model limits and research APIs.
- [Train Expert Zero](docs/EXPERT-ZERO.md) learns from a complete donor expert and compares it with the original receiver. Open **Translate expert → Expert Zero** to compare recorded runs in both directions between Granite and OLMoE.
- [Translate one expert](docs/EXPERT-TRANSLATION.md) lets you pick both models and creates a reversible patch between compatible slots. Use the six presets, a pinned public Hub model or local files. Experimental. Generation requires the local Python worker.
- [Browser guide](docs/BROWSER-WORKBENCH.md) covers navigation, editing and file limits.
- [Simulate an implant](docs/SIMULATION.md) checks router traffic, trains an optional student, and tests output drift before saving a combined patch. Open reports in **Translate expert → Simulate routing & review scores**.
- [Native Studio](studio-native/docs/INSTALLING.md) runs separately on Windows x64 and Ubuntu 24.04 x64 or ARM64. Check the [release notes](https://github.com/rajwardhanspimple/WeightLab/releases) for available packages.
- [Technical reference](REFERENCE.md) covers the binary editor, native commands, builds and research tools. See the [documentation index](docs/README.md) for more guides.

## Develop locally

Use Node.js 22.12+ and Bun 1.5.0. The [repository map](docs/README.md#where-each-directory-belongs) shows where to find the browser, desktop, engines and tests.

```sh
bun install --frozen-lockfile --ignore-scripts
bun run dev
```

Open http://127.0.0.1:3000. Run `bun run typecheck` and `bun run test` before contributing. [Build the public site](docs/SITE.md) or [review the release checklist](docs/RELEASE-READINESS.md).

[Contributing](CONTRIBUTING.md) · [Apache-2.0](LICENSE) · [License scope and third-party notices](LICENSING.md)
