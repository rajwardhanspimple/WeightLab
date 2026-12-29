import {
  parseGGUFStreaming, parseShardedSafetensorsStreaming, parseNpy, parseONNX, serializeNpy, serializeONNX
} from '../../src/core/formatsCodec';
import { TensorIO, linkPackedFp4Record } from '../../src/core/tensorIO';
import { encodeFloat32ToTensorBytes, decodeTensorBytesToFloat32 } from '../../src/core/quantCodecs';
import type { UnifiedModel } from '../../src/core/types';

declare function readSlice(index: number, start: number, length: number): ArrayBuffer;
declare function saveBytes(bytes: ArrayBufferLike): void;
type Part = {name: string, size: number};
type Request = {op: string, files: Part[], tensor: number, row: number, col: number,
  height: number, width: number, value: string, example: boolean};
type Edit = {tensor: number, index: number, bytes: Uint8Array, original: Uint8Array, value: number};
let model: UnifiedModel, io: TensorIO;
const edits = new Map<string, Edit>();
const undo: {prev?: Edit, next: Edit}[] = [], redo: typeof undo = [];
const key = (tensor: number, index: number) => tensor + '/' + index;

async function load(files: Part[]) {
  const sources = files.map(({name,size},i) => ({
    name, size, async readSlice(start: number, end: number) {
      if (end < start || start < 0 || end > size) throw Error('Invalid file range');
      return new Uint8Array(readSlice(i, start, end-start));
    }
  }));
  const first = sources[0];
  if (sources.every(s => /\.safetensors(\.index\.json)?$/i.test(s.name))) {
    const idx = sources.find(s => s.name.endsWith('.json'));
    return parseShardedSafetensorsStreaming(sources.filter(s => s !== idx),
      idx ? new TextDecoder('utf-8',{fatal:true}).decode(await idx.readSlice(0,idx.size)) : undefined);
  }
  if (sources.length !== 1) throw Error('Choose one file or a set of SafeTensors shards.');
  if (/\.gguf$/i.test(first.name)) return parseGGUFStreaming(first,first.name);
  if (first.size > 24*1024*1024) throw Error('ONNX and NumPy files must fit in 24 MiB on Android.');
  if (/\.onnx$/i.test(first.name)) return parseONNX(readSlice(0,0,first.size),first.name);
  if (/\.npy$/i.test(first.name)) return parseNpy(readSlice(0,0,first.size),first.name);
  throw Error('Open a SafeTensors, GGUF, ONNX or NumPy file.');
}

function apply(next: Edit) {
  const id = key(next.tensor,next.index);
  if (next.bytes.every((v,i) => v === next.original[i])) edits.delete(id);
  else edits.set(id,next);
}

function exportCopy() {
  if (model.format === 'onnx' || model.format === 'npy') {
    const tensors = model.tensors.map(t => ({...t, rawBytes: t.rawBytes!.slice()}));
    for (const edit of edits.values()) {
      tensors[edit.tensor].rawBytes.set(edit.bytes, edit.index * edit.bytes.length);
    }
    const isNpy = model.format === 'npy';
    const bytes = isNpy ? serializeNpy(tensors[0]) : serializeONNX(model,model.metadata,tensors);
    const parsed = (isNpy ? parseNpy : parseONNX)(bytes,model.fileName);
    for (const [i,t] of tensors.entries()) {
      const copy = parsed.tensors[i];
      if (copy.dtype !== t.dtype || copy.byteLength !== t.byteLength ||
        t.rawBytes.some((b,k) => b !== copy.rawBytes![k])) throw Error('Reopened tensor mismatch');
    }
    saveBytes(bytes.buffer);
    return {encoded:true};
  }
  const patches = [...edits.values()].map(e => {
    const t = model.tensors[e.tensor];
    return {name:t.source?.name, offset:t.byteOffset+e.index*e.bytes.length,
      original:[...e.original], bytes:[...e.bytes]};
  });
  return {patches};
}

async function processRequest(req: Request) {
  if (req.op === 'open') {
    model = await load(req.files);
    io = new TensorIO(model);
    if (io.getTensorMap().size !== model.tensors.length) throw Error('Duplicate tensor names');
    if (!model.tensors.length) throw Error('No stored tensors found.');
    return {names:model.tensors.map(t => t.name), warnings:model.warnings, format:model.format};
  }
  if (req.op === 'export') return exportCopy();
  let {tensor, row, col} = req;
  if (req.op === 'undo' || req.op === 'redo') {
    const back = req.op === 'undo';
    const change = (back ? undo : redo).pop();
    if (change) {
      (back ? redo : undo).push(change);
      const {prev,next} = change;
      if (back && !prev) edits.delete(key(next.tensor,next.index));
      else apply(back ? prev! : next);
      tensor = next.tensor;
      const cols = model.tensors[tensor].logicalShape.at(-1) || 1;
      row = Math.floor(next.index/cols);
      col = next.index%cols;
    }
  }
  const t = model.tensors[tensor];
  const packed = t.dtype === 'U8' && !!linkPackedFp4Record(t,io.getTensorMap());
  const factor = packed ? 2 : 1;
  const raw = t.isRawOnly;
  const cols = raw ? 16 : (t.logicalShape.at(-1) || 1) * factor;
  const count = raw ? t.byteLength : t.elementCount * factor;
  const rows = Math.ceil(count / cols);
  const clamp = (v:number,max:number) => Math.max(0,Math.min(max-1,v));
  row = clamp(row,rows);
  col = clamp(col,Math.min(cols,count-row*cols));
  const index = row*cols+col;
  const editable = !!count && !raw && !model.isReadOnly && ['F32','F16','BF16'].includes(t.dtype);
  const width = t.dtype === 'F32' ? 4 : 2;
  const original = editable ? await io.readBytes(t.name,index*width,(index+1)*width) : null;
  const id = key(tensor,index);
  if (['edit','preview','restore'].includes(req.op)) {
    if (!original) throw Error('This tensor is read-only.');
    const input = Number(req.value);
    const restoring = req.op === 'restore';
    if (!restoring && (!req.value.trim() || !Number.isFinite(input))) throw Error('Enter a finite number.');
    const bytes = restoring ? original : encodeFloat32ToTensorBytes(Float32Array.of(input),t.dtype);
    const value = decodeTensorBytesToFloat32(bytes,t.dtype,1)[0];
    if (!restoring && !Number.isFinite(value)) throw Error('Value exceeds ' + t.dtype + ' range.');
    if (req.op === 'preview') return {value:String(value),hex:hex(bytes)};
    const next = {tensor,index,bytes,original,value};
    undo.push({prev:edits.get(id),next});
    redo.length = 0;
    apply(next);
  }
  const h = Math.min(req.height,rows), w = Math.min(req.width,cols);
  const top = Math.min(rows-h,Math.max(0,row-Math.floor(h/2)));
  const left = Math.min(cols-w,Math.max(0,col-Math.floor(w/2)));
  const grid: (number|null)[] = [];
  for (let y=top;y<top+h;y++) {
    const start = y*cols+left;
    const block = raw ? await io.readBytes(t.name,start,start+w) : await io.readFloatsRange(t.name,start,w);
    for (let x=0;x<w;x++) grid.push(edits.get(key(tensor,start+x))?.value ?? block[x] ?? null);
  }
  const edit = edits.get(id);
  const bytes = edit?.bytes ?? original;
  let value = String(grid[(row-top)*w+col-left] ?? 'Empty');
  if (['I32','U32','I64','U64','F64'].includes(t.dtype) && count && !raw) {
    const n = t.dtype.endsWith('64') ? 8 : 4;
    const b = await io.readBytes(t.name,index*n,(index+1)*n);
    const v = new DataView(b.buffer,b.byteOffset,n);
    value = String(t.dtype==='U64' ? v.getBigUint64(0,true) : t.dtype==='I64' ? v.getBigInt64(0,true) :
      t.dtype==='F64' ? v.getFloat64(0,true) : t.dtype==='I32' ? v.getInt32(0,true) : v.getUint32(0,true));
  }
  return {tensor, row, col, rows, cols, top, left, h, w, grid, value, editable, changed:!!edit,
    hex:bytes ? hex(bytes) : '', dtype:packed ? 'FP4' : t.dtype, raw, shape:t.logicalShape.join(' × '),
    edits:edits.size, undo:undo.length>0, redo:redo.length>0};
}
const hex = (bytes: Uint8Array) => [...bytes].map(b => b.toString(16).padStart(2,'0')).join(' ');
Object.assign(globalThis,{dispatch: async (text:string) => JSON.stringify(await processRequest(JSON.parse(text)))});
