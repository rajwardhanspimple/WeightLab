import type { Express } from 'express';
import express from 'express';
import { execFile } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { promisify } from 'node:util';

const run = promisify(execFile);
const files = ['source.moex', 'candidate.moepatch', 'report.json', 'simulation.json', 'candidate.moeimplant', 'student.safetensors',
  'expert-zero.safetensors', 'expert-zero.moex', 'comparison.json', 'selection.json'];

// Mounted behind the existing loopback Host, Origin and Fetch Metadata checks.
// Only named presets or commit-pinned public Hub IDs. File paths stay CLI-only.
export function isTranslationModel(value:unknown):value is string {
  return typeof value==='string' && (['deepseek','kimi','inkling','qwen4','granite','olmoe'].includes(value)||
    /^hf:\/\/[a-zA-Z0-9][\w.-]*\/[a-zA-Z0-9][\w.-]*@[a-f0-9]{40}$/.test(value));
}
export function translationRoutes(app: Express, enabled: boolean, root: string) {
  let busy = false;
  const jobs = new Map<string, string>();
  app.get('/api/translation', (_, res) => { res.json({ enabled }); });
  app.get('/api/translation/:id/:file', (req, res) => {
    const dir = jobs.get(req.params.id);
    if (!dir || !files.includes(req.params.file)) {
      res.status(404).json({error: 'Translation expired or unknown file'});
      return;
    }
    res.download(join(dir, 'out', req.params.file));
  });
  app.post('/api/translation', express.json({limit:'2kb'}), async (req, res) => {
    if (!enabled || !req.is('application/json') || req.get('X-WeightLab') !== 'translate') {
      res.status(403).json({error:'Start the local server with WEIGHTLAB_ENABLE_HF=1.'});
      return;
    }
    const { source, target = "qwen4", layer, expert, targetLayer, slot, method, skill } = req.body ?? {};
    const { parent, student, tuneRouter, steps, expanded = false, search = false } = req.body ?? {};
    const sourceJob = jobs.get(parent);
    if (parent !== undefined && (!sourceJob || typeof student !== 'boolean' || typeof tuneRouter !== 'boolean')) {
      res.status(400).json({error:'Expired translation or invalid simulation options.'});
      return;
    }
    const zero = method === 'expert-zero';
    if (zero && (parent !== undefined || !["qwen4","granite","olmoe"].includes(target) ||
        (target !== "qwen4" && (expanded || tuneRouter)) || targetLayer !== 0 || typeof search !== 'boolean' || typeof expanded !== 'boolean' || typeof tuneRouter !== 'boolean' ||
        !Number.isSafeInteger(steps) || steps < 1 || steps > 128)) {
      res.status(400).json({error:'Choose layer 0 and 1–128 steps for Expert Zero.'});
      return;
    }
    const coords = [layer, expert, targetLayer, slot];
    if (!sourceJob && (!isTranslationModel(source) || !isTranslationModel(target) || !['auto', 'learn', 'expert-zero'].includes(method) ||
        !['reasoning', 'three-d'].includes(skill) ||
        !coords.every(n => Number.isSafeInteger(n) && n >= 0 && n < 65536))) {
      res.status(400).json({error:'Check the expert coordinates and method.'});
      return;
    }
    if (busy || jobs.size >= 6) {
      res.status(429).json({error:busy ? 'Another translation is running.' : 'Temporary storage is full. Jobs expire in 15 minutes.'});
      return;
    }
    busy = true;
    const controller = new AbortController();
    res.on('close', () => { if (!res.writableEnded) controller.abort(); });
    let dir: string | undefined;
    try {
      dir = await mkdtemp(join(tmpdir(), 'weightlab-'));
      const args = sourceJob ? ['simulate', join(sourceJob,'out','candidate.moepatch'), '--stream',
          ...(student ? ['--student',join(sourceJob,'out','source.moex')] : []), ...(tuneRouter ? ['--tune-router'] : [])]
        : zero ? ['--target', target, '--source', source, '--layer', String(layer), '--expert', String(expert),
          '--slot', String(slot), '--steps', String(steps), '--skill', skill, '--compare-refit', ...(expanded ? ['--expanded'] : []), ...(search ? ['--search-blends'] : []), ...(tuneRouter ? ['--tune-router'] : [])]
        : ['translate', '--source', source, '--target', target, '--layer', String(layer),
          '--expert', String(expert), '--target-layer', String(targetLayer), '--slot', String(slot),
          '--method', method, '--skill', skill];
      const {stdout} = await run(process.env.WEIGHTLAB_PYTHON || (process.platform === 'win32' ? 'python' : 'python3'),
        ['-m', zero ? 'weightlab_translation.expert_zero' : 'weightlab_translation', ...args, '--out', join(dir,'out')],
        {cwd:root, timeout:600_000, signal:controller.signal, maxBuffer:1024*1024,
         env:{...process.env, OPENBLAS_NUM_THREADS:'2'}});
      const report = JSON.parse(stdout);
      const id = randomUUID();
      jobs.set(id, dir);
      const completed = dir;
      setTimeout(() => {
        jobs.delete(id);
        void rm(completed, {recursive:true, force:true}).catch(() => {});
      }, 900_000).unref();
      res.json({report, id});
    } catch (err) {
      if (dir) await rm(dir, {recursive:true, force:true}).catch(() => {});
      const stderr = String((err as {stderr?: string}).stderr || '');
      const message = stderr.includes('No module named') ? 'Install Python 3.11+ and NumPy in the worker environment.' :
        stderr.split('\n').find(line => line.startsWith('Translation stopped:'))?.slice(0, 300);
      if (!res.destroyed) res.status(422).json({error:message || 'Worker failed. Check Python, memory and Hub access.'});
    } finally {
      busy = false;
    }
  });
}
