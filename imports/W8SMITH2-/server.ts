import 'dotenv/config';
import express from 'express';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  fetchHfTensorSlice,
  getOrLoadHfRepoIndex,
  startOrPollHfRepoManifest,
} from './src/core/hfProxyCore.ts';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT ?? 3000);
const IS_PROD = process.env.NODE_ENV === 'production';

async function startServer() {
  const app = express();
  app.disable('x-powered-by');

  app.get('/api/health', (_req, res) => {
    res.json({ ok: true });
  });

  /**
   * Non-blocking start/poll endpoint for ultra-scale Hugging Face SafeTensors manifests.
   * Responds in <10ms with live byte download progress so reverse proxies never time out
   * on 100+ MB index files (e.g. nvidia/Kimi-K3.1-Pro-NVFP4).
   */
  app.get('/api/hf/model-status', (req, res) => {
    try {
      const repo = req.query.repo;
      const forceRetry = req.query.retry === '1';
      const status = startOrPollHfRepoManifest(repo, forceRetry);
      res.setHeader('X-Content-Type-Options', 'nosniff');
      res.setHeader('Cache-Control', 'no-store');
      res.json(status);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Invalid Hugging Face repository request';
      res.status(400).json({ status: 'error', error: message });
    }
  });

  /**
   * Streams real config.json + model.safetensors.index.json + binary SafeTensors headers
   * from public Hugging Face repositories (no synthetic data).
   */
  app.get('/api/hf/model', async (req, res) => {
    try {
      const repo = req.query.repo;
      const cached = await getOrLoadHfRepoIndex(repo);
      res.setHeader('X-Content-Type-Options', 'nosniff');
      res.setHeader('Cache-Control', 'public, max-age=300');
      res.json(cached.manifest);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to load Hugging Face model manifest';
      const status = /Invalid|Missing/i.test(message) ? 400 : 502;
      res.status(status).json({ error: message });
    }
  });

  /**
   * Proxies an exact HTTP Range slice of real raw tensor bytes directly from Hugging Face Hub.
   */
  app.get('/api/hf/tensor-slice', async (req, res) => {
    try {
      const { repo, tensor, start, end } = req.query;
      const result = await fetchHfTensorSlice(repo, tensor, start, end);
      res.setHeader('Content-Type', 'application/octet-stream');
      res.setHeader('X-Content-Type-Options', 'nosniff');
      res.setHeader('X-Tensor-Dtype', result.dtype);
      res.setHeader('X-Tensor-Shape', JSON.stringify(result.shape));
      res.setHeader('X-Tensor-Bytes', String(result.totalBytes));
      res.setHeader('X-Tensor-Shard', result.shard);
      res.setHeader('Cache-Control', 'public, max-age=3600');
      res.send(Buffer.from(result.bytes));
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to stream Hugging Face tensor slice';
      const status = /Invalid|Missing|exceeds/i.test(message) ? 400 : /not found/i.test(message) ? 404 : 502;
      res.status(status).json({ error: message });
    }
  });

  // Ensure any unknown /api/* request returns JSON rather than falling through to SPA index.html
  app.use('/api', (_req, res) => {
    res.status(404).json({ error: 'API endpoint not found' });
  });

  if (IS_PROD) {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  } else {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`WeightLab server running on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start WeightLab server:', err);
  process.exit(1);
});
