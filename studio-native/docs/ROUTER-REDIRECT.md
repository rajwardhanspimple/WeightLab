# Redirect traffic without moving expert weights
**Exchange router + expert slots** renames the coordinates together. **Redirect router traffic only…** intentionally changes the policy: row A assumes B’s prior scoring function and vice versa, but the expert functions remain at their original slots. Use this if you want a fixed slot to inherit the other slot's routing region without fitting any new weights. It also redirects traffic in the opposite direction. The two operations are not interchangeable.

Open a supported local single-file checkpoint and load its matching binding. Choose the separate traffic-only action, select two distinct slots, then review the byte plan and before/projected-after top-k activations on four mathematical diagnostic vectors. Copy the plan without dismissing review, or stage to a **new** file. Staging rechecks its input digest, chosen operation and pair, every unchanged range, and both output rows. The original is read-only.

Headless two-step workflow:
1. `weightlab-studio --plan-router-redirect TARGET BINDING A B`
2. `weightlab-studio --apply-router-redirect TARGET BINDING A B REVIEW_SHA NEW.safetensors`

Bias-free floating router, explicit bound softmax/top-k with renormalization. Preview uses binary64 dots/softmax and lower slot IDs on exact ties. Fixed inputs are zero, first coordinate, last coordinate, and the deterministic Probe Lab periodic vector. These decisions are not observed token traffic or calibrated scores; a deployed BF16/GPU runtime can differ at near-ties. Whole-model output can change, improve or worsen. This does not align hidden bases, learn where to send tokens, train a gate, or prove imported expert acceptance. Files with ambiguous routers or unrecognized bound graph dependencies are refused.

**Pinned real checkpoint:** IBM Granite Instruct layer 0 rows 0/7 were exchanged in a new full file. Every byte of the 2,669,283,096-byte original and output was compared against a separately constructed two-row transform. Of 4,096 planned bytes, 3,494 actually changed; all other 2,669,279,000 bytes matched. Direct dot products on 36 deterministic diagnostic vectors, including the tied zero control, produced the predicted row exchange; 17 untied vectors changed their ordered top-8 list. This is not a token-frequency or quality estimate. [Numerical receipt](QA-GRANITE-ROUTER.json).
