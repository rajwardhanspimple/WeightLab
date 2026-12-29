# Qwen2.5-0.5B weight excerpt

The browser opens 12,288 original BF16 weights from [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987). Copyright 2024 Alibaba Cloud. [Apache License 2.0](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/060db6499f32faf8b98477b0a26969ef7d8b9987/LICENSE). The [notice](../NOTICE) records the extraction. The excerpt supports inspection and editing. It cannot run inference. Export saves only the three slices.

For each layer 0 self-attention projection we copied rows 0–63 and columns 0–63 from the pinned model.safetensors file. Original tensor names and BF16 bytes are preserved. Shape, offsets and header metadata describe the smaller file. The [embedded slices](../src/core/Qwen2.5-0.5B-excerpt.safetensors) are stored in query, key and value order. The offline build embeds them in the HTML.

| Tensor under model.layers.0.self_attn | Original shape | First byte in checkpoint | SHA-256 of extracted bytes |
| --- | --- | ---: | --- |
| q_proj.weight | 896 × 896 | 300291104 | 457644fb5068a1aa9979d2e8926efa4baacde1f08390241efe856c1ffd5e57ca |
| k_proj.weight | 128 × 896 | 298454304 | f5947d0d49fe7274f61b27f47e1c92d67351845cbda037ee054439c4ea4448b4 |
| v_proj.weight | 128 × 896 | 301896992 | c584561cefac293b4f0464ab2388bae7e1857f24cdb18930d3ae338c439631b8 |

To reproduce a slice, read 64 rows at the listed start, with a 1,792-byte row stride. Concatenate the first 128 bytes of each row. Check the digest before encoding. The landing page selects rows 16–31 and columns 26–41 from each slice. The initial query weight at row 24, column 34 is 0.032958984375.
