# Real trained Granite → MOEX v2

**Local only.** The native Studio can export a trained routed Granite expert from the exact [IBM Granite 3.1 1B A400M Instruct checkpoint](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-instruct/tree/0da7a48b0276d500ce5922fd2b33944091fc6c09). No model download or inference is performed by the application. The external checkpoint is not part of this repository or a package.

1. Open the single publisher file `model.safetensors` (2,669,283,096 bytes). For a matching structural candidate, the inspector offers **Verify known Granite profile…**. This is only an offer to verify, not authentication by name or shape.
2. Pick a layer from 0–23. In the background Studio verifies the entire file SHA-256 `ac02591061f1344027a7e7b11dbb4143f75f166c47dc09b742f5de3ab1dde1d1` and validates the exact known router and fused graph for that layer. Wrong hashes, ambiguous duplicate operators and unknown sidecars fail closed. **Copy binding JSON** is optional. The basis identifier in this preset is domain-separated and bound to this one file; it is not evidence that the Base or any unrelated weights use an identical hidden basis.
3. Choose **Export expert .moex**, an existing slot 0–31 and a new filename. The exporter rechecks source identity, verifies each chunk and reads back the resulting MOEX v2. No router row, other expert or original bytes are changed.
4. Open the new archive as a local model to inspect its canonical gate, up, down roles, source identity and bounded sample. Exporting records stored weights, not model quality.

### Physical-to-logical mapping

The trusted [publisher config](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-instruct/blob/0da7a48b0276d500ce5922fd2b33944091fc6c09/config.json) selects bias-free `GraniteMoeForCausalLM`, 32 local experts, top-8 routing, hidden width 1,024, intermediate width 512 and SiLU. The [Transformers GraniteMoE reference](https://github.com/huggingface/transformers/blob/v4.47.0/src/transformers/models/granitemoe/modeling_granitemoe.py) stores the input matrix as [expert, 2×intermediate, hidden]. Its first half supplies the gate; its second half supplies up. The output tensor is [expert, hidden, intermediate]. The separate router matrix is [expert, hidden]. Verify all dimensions and the exact names, never infer this from two equal half sizes alone.

For this revision every routed expert exports 512×1,024 gate scalars, 512×1,024 up scalars and 1,024×512 down scalars in BF16. That is 3,145,728 **payload** bytes per expert, without a cast, allocation of the full checkpoint, or a reordered transpose. A small synthetic fixture deliberately uses unequal dimensions to test orientation. The existing `weightlab.moex/2` contract and its three role names are unchanged.

### Reproduce with a local executable

    weightlab-studio --granite-binding /local/model.safetensors 0 > layer-0.binding.json
    weightlab-studio --export-expert /local/model.safetensors layer-0.binding.json 0 new-expert.moex
    weightlab-studio --inspect new-expert.moex gate.weight

The first command writes JSON only to standard output; the shell redirection is your choice. The second command refuses an existing destination. For an independent full-byte check, run `node tests/granite-trained-export.mjs /path/to/weightlab-studio /local/model.safetensors`. It hashes the complete public input separately, parses original headers directly, exports the first and last layer/slot pairs, checks both archive manifests, and compares all six resulting BF16 payloads byte-for-byte. See the [trained export receipt](QA-GRANITE-EXPERT.json). Other model files may use a separately trusted binding; this built-in publisher preset accepts only the exact revision above.
