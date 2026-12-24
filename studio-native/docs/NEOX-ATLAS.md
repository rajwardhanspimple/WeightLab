# GPT-NeoX and Pythia stored tensor coverage

Studio recognizes the explicit `gpt_neox.layers.N` structure used by the original [EleutherAI Pythia-14m checkpoint](https://huggingface.co/EleutherAI/pythia-14m/commit/94f7c35d5e9f2e9bac8ca839329f505b4d007d5d). The original pinned SafeTensors file is 28,143,920 bytes, SHA-256 `116a02532db461f91386a5b20f942ff2c8d4de7341e21b55caafc3d7b25f49a1`. Studio displays the actual tensor descriptors and stored values. It does not execute Pythia or infer model quality.

Open the local file. Stack and Exploded display role groups (Attention, Feedforward, Norm) for each of its six decoder layers plus the global embedding/output/norm roles. Layer mode displays its individual tensors. The exact names `attention.query_key_value`, `attention.dense`, `mlp.dense_h_to_4h`, `mlp.dense_4h_to_h`, the two LayerNorms and tied scope-specific biases have explicit roles. Unknown names remain Other. No dense FFN is treated as a routed expert; there is no inferred router or target-edit authority. Fused QKV is a stored projection; Studio does not split attention heads or reconstruct the runtime graph from it.

Optional reproducible original-file test (requires the user-supplied exact checkpoint, not a bundled asset):

    node tests/neox-role-oracle.mjs build/weightlab-studio LOCAL_PYTHIA14M.safetensors

This measures coverage for a specific original architecture/file, not all possible GPT-NeoX derivatives or other architectures. The native self-test adds known-grammar positive and near-miss controls without distributing pretrained files.

[Verified original-file and native results](QA-NEOX-ATLAS.json): all 76 descriptors and 1,216 F16 samples match; 72 true Qt layer-tensor clicks and both 21-slab model views. All six language groups remain distinct.
