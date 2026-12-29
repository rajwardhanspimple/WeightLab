# WeightLab on GitHub Pages

The [landing page](https://rajwardhanspimple.github.io/WeightLab/) and [browser app](https://rajwardhanspimple.github.io/WeightLab/WeightLab.html) are static files. The site uses a dedicated `gh-pages` branch. It has no model server, tracking scripts, remote fonts or user file storage. GitHub receives ordinary page requests. The app uses the offline build with an embedded script hash and a content security policy that blocks network connections. The demo uses only small in-memory patches from Qwen2.5-0.5B. The app opens the original, unmodified sample.

## Build and test

From a clean checkout with the locked dependencies installed, run `bun run build:site`. This builds the offline HTML first and writes the public files to `dist/site/`. A normal `bun run build` replaces `dist`, so run that before the site build.

Serve just that folder with `python -m http.server 4971 --bind 127.0.0.1 -d dist/site`. Run `python scripts/check-site.py` in a second terminal with Python Playwright and Chromium. The test checks responsive layouts, keyboard and pointer selection, sign flips, reset, the downloaded HTML and sample alignment. Run `python scripts/check-explore.py` for edit, undo, restore, export and reopen. The workflow uses the Qwen excerpt and local format test cases.

## Publish

After reviewing the source and the site artifact, copy only the files listed below into a clean checkout of `gh-pages` and commit them there. Keep Pages configured to serve the branch root over HTTPS. Avoid pushing the repository root, test files or local data.

- `.nojekyll`, `index.html`, `styles.css`, `demo.js`, `logo.svg`, `weight-microscope.png` and `WeightLab.html`

Wait for GitHub’s Pages deployment. Run `python scripts/check-site.py https://rajwardhanspimple.github.io/WeightLab/` against the same local build. Recheck the public app after cache propagation. To roll back, revert the deployment commit in the Pages branch.

## Feedback

[The independent user test](https://github.com/rajwardhanspimple/WeightLab/issues/212) requests the browser, operating system, observed outcome after reopening and any obstacles. Use only the built-in sample. Keep the reports separate from automated checks. Reproduce failures and retest fixes before claiming a stable workflow.
