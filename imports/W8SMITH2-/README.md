# WeightLab

WeightLab is a local-first, streaming 3D neural network weight & Mixture-of-Experts (MoE) binary inspector, surgical editor, and lossless `.moex` expert extractor supporting GGUF, SafeTensors, ONNX, NumPy (`.npy`), and `.wmap` snapshots.

## Run Locally

**Prerequisites:** Node.js 20+

1. Install dependencies:
   ```bash
   npm install
   ```
2. Optional: set `HF_TOKEN` in `.env` (see `.env.example`) for authenticated Hugging Face Hub byte-range streaming (gated/private repos and higher rate limits).
3. Start the dev server (Express API proxy + Vite SPA on port 3000):
   ```bash
   npm run dev
   ```
4. Run the offline unit test suite:
   ```bash
   npx tsx --test src/core/*.test.ts
   ```
5. Type-check and build for production:
   ```bash
   npm run lint
   npm run build
   ```
