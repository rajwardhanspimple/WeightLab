import { translationRoutes } from "./src/server/translationServer.ts";
import 'dotenv/config';
import express from 'express';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  fetchHfTensorSlice,
  getOrLoadHfRepoIndex,
  startOrPollHfRepoManifest,
} from './src/core/huggingface/hfProxyCore.ts';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT ?? 3000);
const IS_PROD = process.env.NODE_ENV === 'production';
const HF_ENABLED = process.env.WEIGHTLAB_ENABLE_HF === '1';
if (!Number.isSafeInteger(PORT) || PORT < 1024 || PORT > 65535) throw new Error('PORT must be an integer from 1024 to 65535');
const localhostHosts=new Set(['127.0.0.1:'+PORT,'localhost:'+PORT]);

async function startServer() {
  const app = express();
  app.disable('x-powered-by');
  app.use((req,res,next)=>{
    res.setHeader('X-Content-Type-Options','nosniff');
    res.setHeader('Referrer-Policy','no-referrer');
    res.setHeader('Cross-Origin-Resource-Policy','same-origin');
    res.setHeader('X-Frame-Options','DENY');
    const host=req.get('host')??'';
    const origin=req.get('origin');
    const site=req.get('sec-fetch-site');
    if(!localhostHosts.has(host)||(origin!==undefined&&origin!=='http://'+host)||(site!==undefined&&!['same-origin','none'].includes(site))){res.status(403).json({error:'Local WeightLab accepts same-origin loopback requests only'});return;}
    next();
  });
  app.use('/api',(_req,res,next)=>{res.setHeader('Cache-Control','private, no-store');next();});
  app.use('/api/hf',(_req,res,next)=>{if(!HF_ENABLED){res.status(403).json({status:'error',error:'Remote Hugging Face reads are disabled. Set WEIGHTLAB_ENABLE_HF=1 on the local server and restart explicitly.'});return;}next();});

  translationRoutes(app, HF_ENABLED, __dirname);
  app.get('/api/health', (_req, res) => {
    res.json({ ok: true, runtime:'browser-workbench', hfEnabled:HF_ENABLED, nativeStudioIndependent:true });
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
      res.setHeader('Cache-Control', 'private, no-store');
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
      const { repo, tensor, start, end, revision } = req.query;
      if(typeof revision !== "string" || !/^[0-9a-f]{40}$/.test(revision)){res.status(400).json({error:"A pinned live source revision is required; reopen the source"});return;}
      const result = await fetchHfTensorSlice(repo, tensor, start, end, revision);
      res.setHeader('Content-Type', 'application/octet-stream');
      res.setHeader('X-Content-Type-Options', 'nosniff');
      res.setHeader('X-Tensor-Dtype', result.dtype);
      res.setHeader('X-Tensor-Shape', JSON.stringify(result.shape));
      res.setHeader('X-Tensor-Bytes', String(result.totalBytes));
      res.setHeader('X-Tensor-Shard', result.shard);
      res.setHeader('Cache-Control', 'private, no-store');
      res.send(Buffer.from(result.bytes));
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to stream Hugging Face tensor slice';
      const status = /revision changed/i.test(message) ? 409 : /Invalid|Missing|exceeds/i.test(message) ? 400 : /not found/i.test(message) ? 404 : 502;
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
      // Vite middleware mode otherwise creates a second standalone WebSocket listener.
      // Disable that separate HMR listener for this explicitly loopback-only application.
      server: { middlewareMode: true, ws: false, hmr: false, host: "127.0.0.1" },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, '127.0.0.1', () => {
    console.log(`WeightLab server running on http://127.0.0.1:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start WeightLab server:', err);
  process.exit(1);
});
