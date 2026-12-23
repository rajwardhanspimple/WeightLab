# T5 encoder/decoder feed-forward roles

On the [Google T5-Small checkpoint](https://huggingface.co/google-t5/t5-small/commit/5bf53e1f76b1430d9302d735c613c5f5677e32a6), Studio previously labeled the 24 dense feed-forward matrices **Other**. The hierarchy now shows **Feedforward** in the correct encoder or decoder block. Search an exact tensor name, e.g. `decoder.block.5.layer.2.DenseReluDense.wo.weight`, then choose **Layer** to isolate its block. Matching encoder and decoder ordinals stay separate.

The recognizer follows the [published T5 feed-forward class](https://github.com/huggingface/transformers/blob/v4.47.0/src/transformers/models/t5/modeling_t5.py). It matches only a scoped encoder/decoder layer's `DenseReluDense.wi.weight`, `.wo.weight`, `.wi_0.weight`, or `.wi_1.weight`. The latter two forms describe gated dense projections, **not** routed experts. Unrecognized names remain Other. It does not infer model wiring or generate text.

## Evidence and reproduction

`node tests/t5-role-oracle.mjs /absolute/path/weightlab-studio /local/path/model.safetensors` requires the exact original SHA shown in [the machine-readable receipt](QA-T5-DENSE.json). The assay checks 132 stored names, F32 shapes, byte ranges, role labels and 2,112 real scalar values. Of those, 24 dense matrices are actual T5-Small weights: 12 encoder and 12 decoder. Attention (75), Norm (32) and Embedding (1) counts are unchanged. The gated names are covered by synthetic controls, not this publisher checkpoint. Optional native witness `tests/t5-role-witness.cpp` clicks every dense row and verifies the inspector and selected 3D geometry across all 12 scoped blocks at 125%. No checkpoint is bundled or modified.
