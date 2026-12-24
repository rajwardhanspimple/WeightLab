// Optional independent metadata QA. Do not download or load model weights.
// Input is the publisher's SHA-pinned public index. Tiny scalar payloads below
// are entirely synthetic and cannot verify any original shape or learned value.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {mkdtempSync,readFileSync,writeFileSync,rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join,resolve} from 'node:path';
const [exe,file]=process.argv.slice(2).map(x=>resolve(x));
if(!exe||!file)throw Error('Usage: node tests/granite-index-roles.mjs STUDIO OFFICIAL_INDEX');
const index=readFileSync(file);assert.equal(createHash('sha256').update(index).digest('hex'),'e6fcaa59c4b5c12de1a6c0a2382a6aeea42ce98d0b1de681e649f85b739e07c8');
const names=Object.keys(JSON.parse(index).weight_map);assert.equal(names.length,218);
function role(n){
  if(n==='model.embed_tokens.weight')return 'Embedding';
  if(n==='model.norm.weight'||n.endsWith('_layernorm.weight'))return 'Norm';
  if(n.endsWith('block_sparse_moe.router.layer.weight'))return 'Router';
  if(/block_sparse_moe\.(input|output)_linear\.weight$/.test(n))return 'Expert';
  if(/\.self_attn\.[kvqo]_proj\.weight$/.test(n))return 'Attention';
  throw Error('Unexpected published identifier: '+n);
}
const root=mkdtempSync(join(tmpdir(),'weightlab-granite-index-'));
try{
  const header={},storage=Buffer.alloc(4*names.length);
  names.forEach((n,i)=>{header[n]={dtype:'F32',shape:[1],data_offsets:[4*i,4*i+4]};storage.writeFloatLE(i+.25,4*i);});
  const h=Buffer.from(JSON.stringify(header)),len=Buffer.alloc(8);len.writeBigUInt64LE(BigInt(h.length));const f=join(root,'synthetic.safetensors');writeFileSync(f,Buffer.concat([len,h,storage]));
  const counts={};for(const n of names){const expected=role(n);counts[expected]=(counts[expected]||0)+1;
    const s=JSON.parse(execFileSync(exe,['--inspect',f,n])).selection;
    assert.equal(s.name,n);assert.equal(s.role,expected);const num=n.match(/^model\.layers\.(\d+)\./);assert.equal(s.blockOrdinal,num?Number(num[1]):null);}
  console.log('PASS 218 publisher identifiers, metadata only, 24 language blocks:',JSON.stringify(counts));
}finally{rmSync(root,{recursive:true,force:true});}
