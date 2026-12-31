import { sha256Hex } from '../../core/weightMath';

export const RECEIVER = 'RadixArk/Qwen4-35B-A3B-NVFP4';
export const RECEIVER_REV = 'b5e5f103d0413640b83981af5b9cb932fd0e6d53';
export const donors = {
  qwen4: { name: 'Qwen4 35B-A3B', repo: RECEIVER, rev: RECEIVER_REV, hidden: 2048, inner: 512, layers: 40, experts: 256 },
  inkling: { name: 'Inkling 2 Small', repo: 'thinkingmachines/Inkling-2-Small', rev: '885d78bfca61a7e9a498e33cfa7ad35850533b8c', hidden: 4608, inner: 2304, layers: 40, experts: 384 },
  deepseek: { name: 'DeepSeek V4.1 Flash', repo: 'nvidia/DeepSeek-V4.1-Flash-NVFP4', rev: 'c48dca0146b56d64c8116dbb6fcace8b7cc835f8', hidden: 5120, inner: 2304, layers: 40, experts: 384 },
  kimi: { name: 'Kimi K3.1 Pro', repo: 'nvidia/Kimi-K3.1-Pro-NVFP4', rev: '3af0462972c9cc07e5ba6e0867b44f961ce95e9b', hidden: 3584, inner: 3072, layers: 93, experts: 896 },
};
type Entry = { name: string; dtype: string; shape: number[]; offset: number; length: number;
  shard: string; size: number; headerBytes: number; headerSha256: string };
type Endpoint = {profile: string; container: string; encoding: string; layer: number; slot: number;
  hidden: number; inner: number; repo: string; revision: string};
export type TranslationReport = {
  source: Endpoint; target: Endpoint; method: 'auto' | 'learn'; skill: 'reasoning' | 'three-d';
  calibrated: boolean; relativeL2?: number; compression: number; candidateId: string; baselineId: string;
  projections: Record<string,{packingRelativeL2:number; before:number[]; after:number[]}>;
};
interface Manifest {
  schema: string; source: Endpoint; target: Endpoint & {records:Record<string,Entry>};
  report: TranslationReport; chunks:Record<string,{length:number;sha256:string}>;
  candidateId: string; baselineId: string;
}
interface Change { entry:Entry; before:Uint8Array; after:Uint8Array; }
export interface ExpertPatch { report:TranslationReport; changes:Change[]; }

const check = (ok: unknown, reason='Invalid or damaged WeightLab patch') => {
  if (!ok) throw new Error(reason);
};
const hex = (bytes: Uint8Array) => Array.from(bytes, x => x.toString(16).padStart(2,'0')).join('');
const matches = (a: number[], b: number[]) => JSON.stringify(a) === JSON.stringify(b);
const json = (bytes: Uint8Array) => JSON.parse(new TextDecoder('utf-8', {fatal:true}).decode(bytes));

// The browser writer intentionally supports only the pinned ModelOpt profile.
// Generic GGUF and BF16 patches require the local worker's independent header reader.
export async function readExpertPatch(file: Blob): Promise<ExpertPatch> {
  check(file.size >= 64 && file.size <= 5*1024*1024, 'Choose a Qwen4 .moepatch file');
  const bytes = new Uint8Array(await file.arrayBuffer());
  check(hex(bytes.subarray(0,8)) === '4d50415401000000' && !bytes.subarray(44,64).some(Boolean));
  const n = new DataView(bytes.buffer).getUint32(8,true);
  check(n <= 1024*1024 && 64+n < bytes.length);
  const header = bytes.subarray(64,64+n);
  check(await sha256Hex(header) === hex(bytes.subarray(12,44)));
  const m:Manifest = json(header);
  const t = m.target;
  check(m.schema === 'weightlab.patch/1' && t.profile === 'qwen4' && t.repo === RECEIVER &&
    t.revision === RECEIVER_REV && t.hidden === 2048 && t.inner === 512 &&
    Number.isInteger(t.layer) && t.layer >= 0 && t.layer < 40 &&
    Number.isInteger(t.slot) && t.slot >= 0 && t.slot < 256 &&
    [t,m.source].every(d => d.encoding === 'NVFP4' && d.container === 'safetensors'),
    'This browser supports Qwen4 NVFP4 SafeTensors patches. Use the local worker for other formats.');
  check(m.report.candidateId === m.candidateId && m.report.target.layer === t.layer &&
    m.report.target.slot === t.slot && Object.keys(t.records).length === 12 &&
    Object.keys(m.chunks).length === 24);
  const donor = Object.values(donors).find(x => x.repo === m.source.repo && x.rev === m.source.revision);
  check(donor && m.source.hidden === donor.hidden && m.source.inner === donor.inner &&
    Number.isInteger(m.source.layer) && m.source.layer >= (donor === donors.kimi ? 1 : 0) &&
    m.source.layer < donor.layers && Number.isInteger(m.source.slot) &&
    m.source.slot >= 0 && m.source.slot < donor.experts &&
    JSON.stringify(m.report.source) === JSON.stringify(m.source) &&
    m.report.target.repo === t.repo && m.report.target.revision === t.revision &&
    ['auto','learn'].includes(m.report.method) && typeof m.report.calibrated === 'boolean');
  for (const name of ['gate','up','down']) {
    const stats = m.report.projections[name];
    check(Number.isFinite(stats.packingRelativeL2) && stats.packingRelativeL2>=0 &&
      [stats.before,stats.after].every(bins => Array.isArray(bins) && bins.length === 32 &&
        bins.every(n=>Number.isSafeInteger(n) && n>=0) && bins.reduce((a,b)=>a+b,0)===2048*512));
  }
  const parts = new Map<string,Uint8Array>();
  let pos = 64+n;
  for (const k of Object.keys(m.chunks).sort()) {
    const { length, sha256 } = m.chunks[k];
    check(Number.isSafeInteger(length) && length > 0 && pos+length <= bytes.length);
    const part = bytes.subarray(pos,pos+length);
    check(await sha256Hex(part) === sha256);
    parts.set(k,part);
    pos += length;
  }
  check(pos === bytes.length);
  // The worker serializes keys in lexical order, including nested record fields.
  for (const [prefix,id] of [['old/',m.baselineId],['new/',m.candidateId]]) {
    const hashes = Object.fromEntries(Object.keys(t.records).sort().map(k=>[k,m.chunks[prefix+k].sha256]));
    check(id === await sha256Hex(new TextEncoder().encode(JSON.stringify([t,hashes]))));
  }
  check(m.baselineId === m.report.baselineId && m.baselineId !== m.candidateId);
  const changes:Change[] = [];
  for (const role of ['gate','up','down']) {
    const [rows,cols] = role === 'down' ? [2048,512] : [512,2048];
    for (const suffix of ['weight','weight_scale','weight_scale_2','input_scale']) {
      const key = role+'.'+suffix;
      const entry = t.records[key];
      const shape = suffix === 'weight' ? [rows,cols/2] : suffix === 'weight_scale' ? [rows,cols/16] : [];
      const before = parts.get('old/'+key)!, after = parts.get('new/'+key)!;
      check(entry?.name === `model.language_model.layers.${t.layer}.mlp.experts.${t.slot}.${role}_proj.${suffix}` &&
        entry.dtype === (shape.length ? suffix === 'weight' ? 'U8' : 'F8_E4M3' : 'F32') &&
        matches(entry.shape, shape) && entry.length === (shape.length ? shape[0]*shape[1] : 4) &&
        before?.length === entry.length && after?.length === entry.length &&
        Number.isSafeInteger(entry.offset) && entry.offset >= entry.headerBytes &&
        Number.isSafeInteger(entry.size) && entry.offset+entry.length <= entry.size);
      if (!shape.length) {
        const scale = new DataView(before.buffer,before.byteOffset,4).getFloat32(0,true);
        check(Number.isFinite(scale) && scale > 0 && hex(before) === hex(after));
      }
      if (suffix === 'weight_scale') check(!before.some(v=>v>=127) && !after.some(v=>v>=127));
      changes.push({entry,before,after});
    }
  }
  changes.sort((a,b) => a.entry.offset-b.entry.offset);
  const first = changes[0].entry;
  check(/^model-\d{5}-of-\d{5}\.safetensors$/.test(first.shard) &&
    Number.isSafeInteger(first.headerBytes) && first.headerBytes >= 10 && first.headerBytes <= 100*1024*1024 &&
    changes.every(({entry:e},i) => e.size === first.size && e.headerSha256 === first.headerSha256 &&
      e.headerBytes === first.headerBytes && e.shard === first.shard &&
      (!i || changes[i-1].entry.offset+changes[i-1].entry.length <= e.offset)));
  return {changes,report:m.report};
}

export async function stageExpertPatch(patch:ExpertPatch, file:Blob, undo:boolean): Promise<Blob> {
  const {changes} = patch;
  const first = changes[0].entry;
  const mismatch = 'Select the matching '+first.shard+' shard from the pinned Qwen4 revision.';
  check(file.size === first.size, mismatch);
  const manifest = new Uint8Array(await file.slice(0,first.headerBytes).arrayBuffer());
  check(new DataView(manifest.buffer).getBigUint64(0,true) === BigInt(first.headerBytes-8) &&
    await sha256Hex(manifest) === first.headerSha256,mismatch);
  const fields = json(manifest.subarray(8));
  const spans = Object.entries(fields as Record<string,{data_offsets:number[]}>)
    .filter(([key])=>key!=='__metadata__').map(([,item])=>item.data_offsets);
  let end = 0;
  for (const range of spans.sort((a,b)=>a[0]-b[0] || a[1]-b[1])) {
    check(Array.isArray(range) && range.length===2 && range[0]===end &&
      Number.isSafeInteger(range[1]) && range[1]>=end,mismatch);
    end = range[1];
  }
  check(end+first.headerBytes===file.size,mismatch);
  const parts: BlobPart[] = [];
  let cursor = 0;
  for (const {entry:e,before,after} of changes) {
    const rec = fields[e.name];
    const start = e.offset-first.headerBytes;
    check(rec?.dtype === e.dtype && matches(rec.shape,e.shape) &&
      matches(rec.data_offsets,[start,start+e.length]),mismatch);
    const current = new Uint8Array(await file.slice(e.offset,e.offset+e.length).arrayBuffer());
    const expected = undo ? after : before;
    check(current.length === expected.length && current.every((v,i)=>v===expected[i]),
      'This slot has different bytes. Check the checkpoint and the direction of the patch.');
    parts.push(file.slice(cursor,e.offset), (undo ? before : after).slice());
    cursor = e.offset+e.length;
  }
  parts.push(file.slice(cursor));
  const copy = new Blob(parts,{type:'application/octet-stream'});
  check(copy.size === file.size);
  for (const {entry:e,before,after} of changes) {
    const written = new Uint8Array(await copy.slice(e.offset,e.offset+e.length).arrayBuffer());
    check(written.length === e.length && written.every((v,i)=>v===(undo ? before : after)[i]));
  }
  return copy;
}
