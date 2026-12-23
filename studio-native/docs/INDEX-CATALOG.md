# Browse the index before collecting 96 shards

Open **Actions (Ctrl+K) → Open index catalog without weights**, then select a local SafeTensors index JSON. This path reads **only that file**. The ordinary **Open checkpoint** command is different: it requires the shards and validates their actual headers. Browsing the catalog does not enable exporting, editing, inference or numeric previews.

The isometric atlas displays a bank of up to 12 scoped groups by 12 shards. Tile height is logarithmic **listed-name count**, not learned activity, parameter count or file size. Empty tiles mean no name is listed for that pair. Pick a tile or choose a group and shard from the selectors; each list page has up to 48 names. Paste an exact full name to jump to its bank/page. The selected detail and **Copy membership** identify the original name, a name-derived role, source shard basename and index digest. The visible count for the group/shard combination may be smaller than that group's count across all shards.

The JSON must have one nonempty weight_map, optional bounded metadata, and local SafeTensors basenames. Limits: 96 MiB of index bytes, 600,000 entries, 512 shard names, 8,192 scoped groups, 1,024 UTF-16 code units per tensor name and 64 KiB of root metadata. Duplicate names or root fields, unsafe/ambiguous shard names, malformed input and changed input are refused. Neither basenames nor names establish the existence, shape, dtype, contents or provenance of the files they describe. The declared byte total belongs to the index author. Exact membership is distinct from heuristic operator classification.

## Reproduce the real index comparison

Download only [the pinned public index](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/model.safetensors.index.json). Run:

    weightlab-studio --catalog-only model.safetensors.index.json language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_scale > native.json
    node tests/kimi-index-catalog.mjs model.safetensors.index.json native.json

The optional independent JavaScript check reads the public JSON with the native JSON parser in Node, compares the complete sorted name-to-shard map digest and every language layer count, then examines an explicit scale sidecar's attribution. Neither the app nor its build depends on Node. The normalized digest streams each name in UTF-16 code-unit sort order as UTF-8, a NUL, its UTF-8 shard basename and a newline. The raw SHA-256 identifies the original index bytes.

[Local measured results](QA-KIMI-CATALOG.json): 59,776,878 index bytes; 497,340 names, 96 shards, 93 language ordinals. Layer 1 has 5,404 names across its shards. An actual compact 125% native dialog located layer 92/expert 894/w3 weight_scale in shard 93, copied its attribution and cleared the selection on a miss. No Kimi weight values, index-declared 1.56 TB payload, Kimi-to-target transfer or model-quality claim follows. No index, checkpoint or expert binary is included in the project.

## Find a tensor without knowing its exact name

Choose **Find names…**. In **Words anywhere in a scoped group**, select the layer or other scope and enter terms in any order; every term must occur in the same real name, ignoring case. For instance, in Language layer 92 the query “experts.894. w3 scale” locates the w3 scale sidecar without typing its long prefix. The search uses a bounded batch per UI event so a changed query can replace an unfinished one.

For an index-wide lookup choose **Exact-case prefix across all names** and type the beginning of a full tensor path. Results use the stored, sorted catalog and display 32 names per page without copying the whole index into widgets. Up/Down from the field changes the selected result; Enter or **Show in atlas** jumps to its exact bank, page and original source shard. Empty results, Cancel and superseded queries do not select an unrelated tensor. The **Locate** button still requires an exact full name.

The optional C++ comparator tests/catalog-semantic-snapshot.cpp builds against each compared source version. It hashes every stored name, shard, group scope, ordinal, assigned role and explicit expert slot; it also independently parses the narrowly optimized Kimi packed-weight/scale grammar. Shared-host before/after times and limits are recorded in QA-CATALOG-FINDER.json. This benchmark concerns one local JSON index, not model inference, every architecture, or a hardware FPS claim.
