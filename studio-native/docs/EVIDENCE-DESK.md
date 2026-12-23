# Evidence Desk: read an existing measured holdout, not a new inference run

Use **Open file… → WeightLab evaluation report** and choose a scored `weightlab.expert-eval-report.v1` causal-target-logprob report. It opens a separate native dialog; closing it leaves your checkpoint and selected tensor intact. The same view is available with `weightlab-studio --report FILE.json`; `--inspect-report FILE.json` prints a read-only summary without a display.

- Check the dataset, identity control, independent groups and scored tokens. A failed identity control withholds the treatment comparisons. An internally inconsistent passed control or reversed interval is refused.
- The score table shows mean negative log likelihood (NLL) and perplexity, both lower-is-better. A paired **gain** is reference NLL minus treatment NLL. The point marks the reported gain; the whisker marks its reported interval; zero is marked. The component does not invent intervals if the report withholds them.
- Select a holdout domain to view only that portion. **Copy comparison values** retains exact useful decimals and the ordered bounds, without closing the report.
- An interval spanning zero does not establish an improvement. A nonzero holdout result still is not proof of broad skill transfer or general quality. Source provenance, any multiple-comparison limitation, and that these are imported measurements remain visible. This viewer validates the supported structure, not the authenticity of a caller’s claims.

**Example:** open the original project's `examples/public/evaluation/granite-wikitext.json`. Its recorded 24 WikiText groups and 1,512 scored tokens per condition compare baseline, identity copy, same-model donor and candidate. The identity metrics matched and all three paired intervals cross zero. The app displays the saved result; it does **not** run Granite or recreate this experiment. To verify the imported values independently, use `node tests/evidence-report-check.mjs /path/to/weightlab-studio /path/to/granite-wikitext.json`.

The viewer recognizes the causal report kind only. It rejects unknown score kinds, malformed structures, invalid interval bounds, and reports over 8 MiB; no network, scripts or model execution occur.

**Internal consistency is checked, not provenance.** For each supported overall/domain contrast, the displayed point gain must agree with reference mean NLL minus treatment mean NLL up to floating-point rounding. Each finite perplexity must agree with its own arm’s mean NLL in log space. A percentile interval may legitimately omit its point; the viewer does not reject it for that alone. These checks neither authenticate a report nor reconstruct the experiment or its bootstrap from aggregate values.

The always-visible outcome line explicitly says **Imported · not rerun** and separates no-established-improvement, missing uncertainty and failed-identity outcomes above the scrolling table. A passed identity control alone does not demonstrate successful replacement.

When routing counters were recorded, **Explore observed routing…** opens the [routing observatory](OBSERVED-ROUTING.md). It preserves the distinction between scored tokens and recorded positions, and between a missing domain histogram and a zero load.
