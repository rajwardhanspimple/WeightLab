# WeightLab × Basalt | reproduce the study

[Findings and status ledger](BASALT.md) · [Notebook](../../notebooks/WeightLab-Basalt.ipynb) · [Protocol](../../scripts/research/basalt/protocol.json)

Use Bash, Python 3.12 and a new **private directory outside the repository**. These commands are staged. The plan uses metadata only. No script downloads a model automatically.

~~~bash
# Start at the extracted WeightLab root.
T="$PWD/scripts/research/basalt"
D="$HOME/weightlab-private"
W="$D/arc-run"
umask 077
mkdir -p "$D"
python3.12 -m venv "$D/python"
source "$D/python/bin/activate"
python -m pip install -r "$T/requirements.txt"
python -m unittest discover -s tests/unit -p test_basalt.py
python "$T/study.py" plan --work "$W"
python "$T/gate.py" --directory "$D"    # exit 2 if not live; no pack yet
# Existing app checks, separately, with Node >=22.12:
npm ci --ignore-scripts
npm run verify
~~~

**Replay now:** point `CAPTURE` in the notebook at a directory containing `manifest.json`, `observed.json` and `routes.tsv.gz` from the instrumented runner. Set `EXPERIMENT` to the enclosing run for comparisons. The equivalent CLI command is `python "$T/study.py" replay --work "$CAPTURE"`. With no evidence the notebook displays a blocker and skips experimental plots; `WEIGHTLAB_STRICT=1` raises instead. The CLI fails with a nonzero exit. Digests detect inconsistent files, not a dishonest author. Use only your own or independently verified captures.

**Live only:** Linux x86-64, physical GPU 0 with `sm_120` or `sm_121`, Linux driver 580.95.05+, CUDA toolkit and cuBLAS 13, NVML, GCC 13+, CMake 3.30+, Ninja, Git and uv. The Linux prebuilt references glibc 2.38 and GLIBCXX_3.4.32. Ubuntu 22.04's glibc 2.35 is too old for this recipe. See [upstream building notes](https://github.com/jesdga95/basalt/blob/bb70ebecd4fa0a0413aceaa42922f36b3fe810b7/docs/building.md). Use two fresh checkouts; the build helper checks the commit and patch, uses the engine's `uv.lock`, compiles and records each binary digest.

~~~bash
V="$D/basalt-vanilla"
P="$D/basalt-patched"
for dir in "$V" "$P"; do
  git clone --depth 1 --branch v0.8.0 https://github.com/jesdga95/basalt.git "$dir"
done
python "$T/build.py" "$V"
python "$T/build.py" "$P" --patched
for policy in default constrained; do
  python "$T/gate.py" --directory "$D" --binary "$P/bin/basalt" --policy "$policy"
done
~~~

Without the pack, expect exit 2. **Stop unless both reports say `host_ready: true` and the missing pack is the sole blocker.** Only then, using an installed Hugging Face `hf` CLI, fetch the pinned artifacts. Inspect remaining disk before starting. Nothing below ran on the audit host.

~~~bash
PACK="$D/Qwen4-35B-A3B-NVFP4.basalt"
A="$D/ARC"
hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt \
  --revision fde27ca96fb02865c677d689a453ae23e826ddfb --local-dir "$D"
for policy in default constrained; do
  python "$T/gate.py" --directory "$D" --binary "$P/bin/basalt" \
    --policy "$policy" --pack "$PACK" || break
done
# Continue only after BOTH say LIVE_BASALT.
hf download allenai/ai2_arc --repo-type dataset \
  ARC-{Challenge,Easy}/{train,test}-00000-of-00001.parquet \
  --revision 210d026faf9955653af8916fad021475a3f00453 --local-dir "$A"
args=(--work "$W" --patched "$P" --pack "$PACK" --data "$A")
python "$T/study.py" benchmark "${args[@]}" --vanilla "$V"
python "$T/study.py" replay --work "$W/benchmark/traced/0-cold"
python "$T/study.py" discover "${args[@]}"
python "$T/study.py" shortlist --work "$W"
~~~

Read the shortlist before setting `LAYER`, `TARGET` and `DONOR`. Only training inputs are used. No candidate means no placement experiment. Use the highest-ranked candidate that passes the compatibility screen; log rejected choices. Do **not** change thresholds after looking at test answers.

~~~bash
python "$T/study.py" seal "${args[@]}" --pair "$LAYER" "$TARGET" "$DONOR"
# Save the printed canonical lock digest independently, then pass it once:
python "$T/study.py" final "${args[@]}" --lock-sha "$LOCK_SHA"
python "$T/study.py" report --work "$W"  # read-only recomputation
~~~

At seal time the pilot must match the baseline token, native reported scores and complete FP32 head hash on a discovery example. The final command creates `holdout.started` **before** decoding test records. If interrupted, keep the failure and do not retry on this holdout. A local marker is not tamper-proof or a global lock across copies. Archive the gate, lock, output, traces, logs and both receipts privately; never commit raw model files.

## What the code checks

**Observer.** In the pinned source see `src/program/serve/{prefix_anchor,decode_loop}.hpp`, `src/models/qwen4exp/prefill/routing.cpp` and `decode/verify/{record_layer,execution,sampling}.cpp`. The final prompt input goes through the verifier. Classify by absolute input position, not the kernel name. For P prompt tokens and G outputs, expect P prefill inputs and G−1 decode inputs per layer: the last generated token has not been fed back. A one-token score therefore has no decode input row. The decode patch captures actual CUDA-graph copies and reads only after synchronization. Environment switches `WEIGHTLAB_TRACE`, `WEIGHTLAB_LOGITS` and `WEIGHTLAB_ROUTE` are absent by default. The observer wraps the same native server callbacks on all arms; it never infers token IDs by re-tokenizing text.

**Telemetry.** `serve/handler.py` exposes `/health`; `serve/prometheus.py` exposes GPU and RAM expert gauges through `/metrics?format=prometheus`. `serve/service_core.py` and `serve/service_finish.py` provide engine timings and request totals. The log's `acc=` is draft acceptance, **not accuracy**. Use isolated localhost port 8080, one running request, no prefix reuse, int8 KV, context 8,192, seed 1729, temperature 0, top-p 1, reasoning off and top-20 logprobs. `spec=0`, `suffix-draft=0` and no relaxed drafting; reject observed drafts or cache reuse. `resident-experts` allows a host mirror, not guaranteed full GPU residency. `kv-resident` is not used at this context.

`adapter.rows` normalizes phase, token index, layer ID, eight distinct expert IDs and routed probabilities, top-k renormalization, shared count and known static VRAM membership. Unknown does not mean host or SSD. Layer wall/CUDA times, per-token cache hits, shared gate amplitudes and PCIe counts/bytes/time stay null: this patch has no trustworthy counters for them. Offloaded expert selections and file reads are not DMA operations. `adapter.ingest` reports WeightLab-style `traceSpec`, `assignmentsByExpert`, `gateMassByExpert` and `targetTokenOccupancy`. The last is selections divided by input positions. Router heatmaps divide summed gate weight by positions. The Basalt schema stays separate: a reroute is not the existing same-model donor arm.

**A.** Run three rotated repetitions of vanilla, patched-off, traced and constrained-off. Each server receives the same prompt first cold, then warm with prefix reuse cleared. “Cold” is a new ready server, not a cold OS disk cache. Compare exact output tokens **and** reported logprob hashes at each stage. Retain all mismatches. Compare tracing to patched-off and hardware policy to patched-off, never to one another. Only the reserve changes (1,024 → 6,144 MiB). Require measured expert VRAM bytes to decrease in every matched pair before attributing a tier change. Without this contrast the hardware result is inconclusive. Report absolute paired differences and medians by stage, including the count of known observations for each metric. TTFT is server first-token minus start in ms, rates are Basalt's tokens/s, and cache rate is hits/lookups when defined. Peak GPU bytes are whole-card samples and peak host bytes are summed process-tree RSS, sampled about every 100 ms plus probe time. Sampling misses spikes; RSS can double-count shared pages.

**B.** Select 32 training rows and 128 locked test rows per task by sorting hashes of seed, file digest and row number. Rank at most one pair per layer by opposite training-only task contrasts in mean gate mass, then retain at most eight pairs. Require each expert to have support on at least four discovery prompts, cosine ≥0.20 between discovery mass profiles, same layer/architecture, hidden 2,048, intermediate 512, SwiGLU and exact v6 type-40 NVFP4 encoding. Check positive finite scales, full-rank gate/up/down projections, each norm ratio ≤1.25 and normalized squared QR subspace overlap ≥0.20. These are exclusion screens, not evidence of semantic compatibility. No layer permutation, cross-model substitution or fitting.

Use (1) baseline, (2) identity copy with a no-op routing hook, (3) a router-only exchange of two IDs and (4) a physical exchange of their complete slots under an unchanged routing map. Only two new files are written; the original is read-only. Recompute the experts-section digest, verify every section and whole file, read both slots back and reconstruct the original SHA-256 by inverse streaming. To roll back, select the unmodified original. Require matching eligible positions, rank, original IDs, activation rate and gate mass after undoing the control's label exchange. Reject identity drift on full-head hashes, scores or tokens. A mismatch invalidates pooled scoring.

**Scoring.** Each final answer is limited to one generated token; strip whitespace, uppercase and compare with the mapped letter. Non-answers count as wrong; no retries. Compare paired binary results on ARC-Challenge against both baseline and reroute. Require ≥2 percentage points gain over each, both lower 95% confidence bounds above zero, nonzero intervention exposure and a lower ARC-Easy retention bound no worse than −1 point versus baseline. Use 10,000 seeded paired bootstrap draws; disclose per-question deltas, both flip directions, intervals, sampled cost differences and retention failures. Sparse or tied pairs can give degenerate intervals; these are pilot estimates, not proof of general capability. Do not interpret a missing run as a null effect.
