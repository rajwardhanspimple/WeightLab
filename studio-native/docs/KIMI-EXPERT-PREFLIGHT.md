# Kimi expert preflight: what a descriptor does and doesn’t establish

Use this to compare the storage contract of a specific indexed Kimi expert against a verified local WeightLab v2 expert archive. Does the source expose the operators, storage and coordinate space that the reference assumes? Here a direct transplant is **not supported**. No Kimi tensor payload is needed or read. No training, fitting, generation, archive export or checkpoint write is performed.

## Open it

1. Choose **Ctrl+K → Open index catalog without weights** and the pinned [Kimi K3.1-Pro index](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/model.safetensors.index.json). **Kimi preflight…** is available only for this exact index.
2. Choose the matching [publisher config](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/config.json) and model-00002-of-000096.safetensors, its first 818,704 bytes, or its raw **818,696-byte JSON header**. When opening a shard the app stops at the end of the header. It checks the three precise metadata digests, not the whole weight file.
3. Pick **L 1–92** and **E 0–895**. Layer 0 is dense and has no supported routed slot. Select a row to see its full tensor name, shard, stored shape, dtype and absolute half-open byte interval when the pinned header proves those facts. In other shards, a name is not evidence of dtype, shape, offsets or values. Unknown is intentional.
4. Optional: **Compare .moex…** verifies the actual reference file and its chunks before showing its dimensions, precision and declared router. This reads the *reference* expert bytes, not Kimi tensor payloads. Cancel leaves the prior selection/reference unchanged. **Copy evidence** returns a machine-readable report, not a binding.

    weightlab-studio --kimi-expert-preflight model.safetensors.index.json config.json shard-02-header.json 1 895 reference.moex

The reference is optional. Standard output is JSON; a wrong metadata pin or malformed reference produces an error instead of an apparent compatibility result. Keep your source and reference files private.

## Read the widths and boundaries correctly

- The config declares a **7,168 residual width**, **3,584 routed latent width** and **3,072 routed intermediate width** with 896 routed experts, 2 shared experts, top-16 and a sigmoid router. The width chart uses **one linear scale**, not node counts, runtime activity, learned feature alignment or an inferred sequence of operators.
- In the layer-1 header the layer-level latent down [3584,7168], latent norm [3584], and up [7168,3584] are separate BF16 tensors. The router matrix and its correction are separate too. Six per-expert U8 planes do not describe the entire residual-to-residual operator.
- The source says **situ**, **mxfp4-pack-quantized**, 4-bit groups of 32 and U8 scales. The existing .moex v2 profile uses SwiGLU and its own float or group-16 NVFP4 contracts. Do not reinterpret one as the other. Matrix dimensions are not proof of a compatible operator, a learned basis mapping, router acceptance or comparable model quality.
- For **L1/E895**, the six planes span **[16,780,344,336, 16,797,891,600)** in shard 02: 17,547,264 stored bytes, not bytes verified or copied. For **L92/E895**, the index points to shard 93; the supplied shard-02 header cannot describe those six ranges. The report leaves shape, dtype and offsets unknown. The historical static coordinate sampling study (source repository: `docs/research/STATIC_REPLACEMENT.md`, not included in this native package) has its own distinct inputs and evidence requirements; this does not reproduce it.

## Verification

The local optional C++ descriptor oracle compared the original raw header to all 11 role rows for all **896** layer-1 slots: **9,856 row checks**, of which **5,376** per-expert planes are unique (five layer-wide roles repeat by design). A further **4,004** later index-only checks covered all 91 other routed layers and four dispersed slots; unobserved dimensions and ranges remained unknown. Two compact native Qt replays opened the actual catalog action, chose config and header, verified a real Granite BF16 .moex, compared L1/E895 and L92/E895, and copied an exact receipt. The narrower dialog used 513×340 logical pixels at 150%. The compact CI suite checks unsupported metadata/reference refusals without shipping or fabricating an authentic index, model or expert payload.
