# Four independent forward states, one verified tensor read

The four-condition Granite token study now advances the four simulations together, one layer at a time. Original tensors are authenticated and materialized **once for that layer**, then the immutable coefficients are shared by the four independent calculations. The solver does not reuse another arm’s hidden state, attention, router choice, expert output or vocabulary result. The copied-identity arm still creates its own source bytes when it visits the targeted expert and independently runs the operators. The ordinary single-original score uses the same solver with one arm.

There is **no cache between runs**. Each new run checks the exact config and index and streams **both complete original shards**, recording per-tensor hashes over that same authenticated stream. When loading a tensor for computation, it checks the exact verified interval and its individual digest before sharing any bytes. Inputs are read-only. The canonical donor’s existing archive validation is unchanged. Cancellation is checked during both verification and computation, including an independently executing identity attention. No weights, private logits or source files are committed.

## Measured result

For literal IDs **39,418,31551**, materializations fell from **872 to 218** for the same 218 unique source tensors. Cumulative original tensor payload read again for the calculations fell from **10,677,002,240 to 2,669,250,560 bytes**: **75% fewer reread bytes**. This does not include or remove the compulsory initial whole-file verification. It does not mean the entire app runs four times faster.

The [serial measurements](QA-VERIFIED-FORWARD.json) record reference → final → final → reference on one shared Debian x86-64 host, with fresh full checks per run and peak resident memory from wait4. These are warm-host observations, not a Windows, GPU or universal performance promise. The full private compact result produced one identical SHA-256 across all runs, covering all 393,216 vocabulary logits, ranks, traces and four conditions for those two targets. An original-only trained four-target report and a never-exposed four-arm report also matched the older complete reports byte for byte. The actual compact GUI’s copied report matched its predecessor byte for byte. Exact rechecks supplement the separate original-source [numeric oracle](TOKEN-CONDITIONS.md).

The small native self-test also checks all 3,072 position/rank-to-physical-slot selections for four deliberately different routes across 24 layers, refuses invalid rank entries, and retains the full native GUI suite. This synthetic fixture does not stand in for the private real-model parity checks.

## Repeat privately

The optional C++ helper tests/token-study-profile.cpp links to Studio’s ordinary core objects. Run it against the original local Base index and canonical Instruct expert archive on the same host/build flags; alternate the pre-change and final executables. It records elapsed milliseconds, per-tensor materializations, cumulative bytes and a digest of the full serialized result, not the private logits. Use an OS peak-resource tool for memory. Add --cancel-identity to test an actual cancellation during independently computed layer-1 identity attention. No optional helper or external runtime is needed by the delivered desktop app.
