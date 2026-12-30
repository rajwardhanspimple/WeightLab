# Local physical MoE storage atlas (read-only)

Issue #95 is a source-architecture accuracy problem. The earlier browser MoE view called the actual Granite Instruct file dense, although its original fused expert descriptors are present. It also treated the actual OLMoE third shard as a complete synthetic 320-expert, Top-2 layout, although the original local shard includes a partial layer. The corrected **local source atlas is read-only**. It does not alter the existing model-operation, writer, patch-journal or export-validation code.

## Use the atlas

Open a local SafeTensors/GGUF file or selected local shards in Studio, then open **MoE 3D**. Choose a physical layer, then select an expert slot using the numbered input or coverage cells; there are at most 64 cells per page. Each cell contains four named coverage positions: gate, up, down, routed router. An outlined dark stripe means **unestablished**, not a zero tensor or an inactive expert. Complete gate/up/down descriptor sets and complete sets with a local router are counted separately. Inspect an actual role to see the original tensor descriptor name, file/shard, dtype, physical subshape and exact absolute file-byte interval (or a strided address set). Separately named shared expert projection and shared mixing gate descriptors are never counted as routed expert slots. Copy the complete descriptor receipt for evidence; the clipboard contains descriptor metadata, not original weight payload.

An exact descriptor extent comes from a known packed expert axis or explicit known row-router layout. Split-only descriptors without an exact axis establish only an observed lower bound. Shape/range inconsistency, duplicate physical role address, absent layer/member, and unresolved orientation do not become invented intervals. Unknown architecture is not a dense-model classification. Runtime top-K is always **unknown** in this local descriptor-only tool. Original payload, token-specific routing, quality, complete checkpoint membership and operator equivalence are not established by it.

The local atlas has no whole-slot edit or export action and never routes to an edit workflow. The existing global export button is replaced with an explicit read-only status in this local view, and existing global write shortcuts are disabled while it is active. Existing explicit offline synthetic demo and explicit live-source navigation remain unchanged, with prior source disclosures; the new atlas makes no claim about their numerical validity or source manipulation. Previously reviewed general Studio and legacy engines remain in source. A prior actual authored complete local legacy example exposed a blocked export when top-K metadata was unknown. **That blocked operation remains blocked/unverified; no retry, validator change, bypass, or successful new Save claim.** A true fix to that separate operation would require independent authorization and evidence. No modification to existing export validators, writer logic or mutation paths is part of this milestone.

## Known source geometry

For a supported declared row-major scalar-word fused input tensor `[E,2F,H]`, the selected expert gate and up shapes are `[F,H]`. Gate starts at element `e*2*F*H`; up starts immediately after its `F*H` elements. For a separate `[E,H,F]` down descriptor, the selected leading-axis slice is actual `[H,F]`. Range derivation requires complete aligned declared storage block geometry and exact tensor byte length.

For a known row router `[E,H]`, selected row is physical leading expert axis. For a uniquely established transposed router `[H,E]`, expert `e` selects a word at relative byte `e*wordBytes+j*E*wordBytes` for every physical hidden index `j`. The total selected byte count is **not** a contiguous byte range length. An ambiguous square router is unestablished unless a specific named source layout proves its row orientation. All of these are **address descriptions only**, not new gather/scatter/edit authorization. Existing legacy transposed write/export behavior and unsupported protected ranges are outside this read-only proof.

Actual original header-only comparisons against the independent preregistered source oracle:
- **Granite Instruct:** 24 ×32 physical expert slots; 3,072 exact gate/up/down/router role addresses. Known fused input gate/up halves documented separately from down and router.
- **OLMoE original third shard:** 835 local original projection descriptor ranges plus 256 local router rows = 1,091 local rows. Layer 11 has 22 gate/up/down complete slot triples, no local router, and lower-bound slot extent 64. Layer 12–15 each have complete 64 slot triple and router row sets. This does not establish index-only membership for unseen shards; native [authenticated index/physical cutaway](../studio-native/docs/OLMOE-SHARD-CUTAWAY.md) is a separate source workflow.
- **Qwen3.6 original first two header ranges:** 2,048 exact routed role/router rows in two observed text layers and eight separately named shared projection/mixing gate rows. No ranges inferred for 38 unseen text layers and no full weight payload claim.
- **Authored mixed source:** fused, split, strided and ambiguous square control; separate shared-only group is not promoted to a routed layer. For an explicit transposed E1 descriptor the actual address set is first absolute byte2737 plus stride8 for three 4-byte words. Report address sets, not an invented contiguous slice or fake runtime traffic.

Total **6,219 exact original header-backed role address records** (layer/slot/role, source name, tensor name, dtype, stored shape, absolute byte start, selected byte count). The original source headers and private independent oracle were read locally; no new model data is committed. No hidden fitting, model run or training.

## Reproduce and delimit

```sh
npm run typecheck
node --import tsx --test tests/browser/storage/physicalMoEInventory.test.ts
npm test
npm run build
npm run check-bundle
```

[Actual read-only QA](QA-BROWSER-PHYSICAL-MOE.json) · [View/edit capability matrix](VIEW-AND-EDIT-CAPABILITY-MATRIX.md) · [Architecture evidence](ARCHITECTURE-EVIDENCE-INDEX.md) · [Native command scopes](../studio-native/docs/COMMANDS.md). The new read-only architecture inventory does not certify arbitrary formats, original full model inference, expert manipulation, unverified legacy export, learned basis transfer or physical user hardware.
