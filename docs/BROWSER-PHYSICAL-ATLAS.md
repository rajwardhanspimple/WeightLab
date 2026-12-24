# Browser stored physical atlas and declared ONNX graph

Addresses genuine private issue #84 on the integrated WeightLab main (c34fc4a0…). The previous browser graph conflated encoder/decoder same-ordinal groups, labeled any non-attention group FFN/SwiGLU and drew an invented serial execution path between sorted stored descriptors. The native C++ atlas already has separate physical scopes; this correction is specifically the browser Graph/DAG lens.

## Scope and source truth

For tensor containers (e.g. SafeTensors, GGUF, NumPy and tensor-only ONNX), the browser constructs **stored name-based physical groups**: language layer, encoder block, decoder block, vision/audio block, auxiliary, global, or unresolved scope; explicit recognized storage role, with unknown left as Other. Exact stored byte counts and stored element counts are separate. A named attention or FFN projection is not proof of an activation/operator. Quantization scale sidecars, routers and expert projections retain separate roles. No invented execution edges. This correction does not claim every other browser 3D lens understands all possible scoped/unknown architectures; original editor and native contracts remain distinct.

An actual ONNX NodeProto graph is different: its declared producers and consumers, value names and graph nodes are retained. Nodes are ranked using actual declared edges. Same-depth branches lie side-by-side, independent nodes remain unconnected, skip-rank edges route outside intervening nodes, and actual edge producer/consumer/value labels are accessible. Missing graph nodes use storage grouping only, not a fictitious execution graph. Optional blank values never create edges.

Open a local checkpoint → Studio → DAG. Stored groups have distinct scope banks and bounded role shelves per physical ordinal, named role labels (including Other), actual stored bytes and tensor cardinality, full description/byte counts in tooltips, keyboard-accessible group nodes and intact exact tensor selection. The selected group stays visible when selection changes; Fit fits the current physical graph, with the selected tensor strip outside (not obstructing) the graph viewport. Use zoom for detail in short viewports. Local file source/canonical browser editing remains unchanged.

## Exact independent original-header controls

The [metadata-only oracle](QA-BROWSER-PHYSICAL-ATLAS-ORACLE.json) contains all original descriptor names, dtype, shape, absolute offset, byte count, expected explicit scope, ordinal and role. The original pretrained file bytes are **not bundled**. Public pinned source revisions:
- [EleutherAI Pythia14m 94f7c35d](https://huggingface.co/EleutherAI/pythia-14m/tree/94f7c35d5e9f2e9bac8ca839329f505b4d007d5d), original full SHA256 116a02532db461f91386a5b20f942ff2c8d4de7341e21b55caafc3d7b25f49a1.
- [Google T5-Small 5bf53e1](https://huggingface.co/google-t5/t5-small/tree/5bf53e1f76b1430d9302d735c613c5f5677e32a6), original full SHA256 bd944e5f1b3ad9b70dd9d00010a517059e19265671076b8b0a4a58d9491842bc.
- [Google FLAN-T5-Small 612f19e](https://huggingface.co/google/flan-t5-small/tree/612f19e016da6cdc0817734692bb8ed5da2a8a39), original full SHA256 495fa51e204676f1a857a9fc13c4c89f3f5ba9f480b898cebca02add25e6d749.

Place these exact local files in an authorized local folder as pythia/model.safetensors, t5/model.safetensors, flan/model.safetensors. No source downloader or pretrained payload is executed in CI.

```sh
node --import tsx scripts/verify-physical-atlas.ts docs/QA-BROWSER-PHYSICAL-ATLAS-ORACLE.json LOCAL_SOURCE_ROOT
```

That test permits only actual raw header-prefix reads, validates exact header SHA and every original name/dtype/shape/offset/length plus scope/ordinal/role, all graph node membership once, byte and element totals, scope columns and zero assumed execution edges. An optional third argument supplies an alternate authored five-operation ONNX diamond with the same declared control. The default user-facing test creates the synthetic fixture in TypeScript. All original 398 descriptor tuples matched; Pythia 21 groups, T5 38, FLAN 51. The separate independently authored actual ONNX test preserves five nodes/four genuine edges and independent branch. Whole source SHA was checked on the locally available originals separately from the header-only graph test. No inference/training or general model-quality claim.

[QA results](QA-BROWSER-PHYSICAL-ATLAS.json) record independent actual UI evidence, complete 255 tests and bundle. [Verified original integration baseline](QA-FULL-INTEGRATION.json) records the prior exact merged root source, all five actual main-push gates and prior retained editing/entry controls. Actual independent browser proof clicked all 110 original role-group centers, selected the exact tensor/membership, checked six compact keyboard selections each on Pythia and FLAN, and verified the authored ONNX branch and value arrows. Six real heatmap cells, bit edit/Undo/Redo/Revert and the exact prior grid export still passed. This change is a specific graph correction, not certification of every browser or native edit. Other MoE name grammars such as Granite packed expert projections and Qwen nested text-model scopes need their separately verified coverage.
