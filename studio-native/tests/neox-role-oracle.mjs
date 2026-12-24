// Exact independent trained GPT-NeoX naming, geometry, and physical F16 sampling.
import fs from 'node:fs';import crypto from 'node:crypto';import assert from 'node:assert/strict';import {execFileSync} from 'node:child_process';
const [exe,file]=process.argv.slice(2);if(!file)throw Error('Usage: node neox-role-oracle.mjs CLI LOCAL_PYTHIA14M.safetensors');
const raw=fs.readFileSync(file),hash=crypto.createHash('sha256').update(raw).digest('hex');assert.equal(hash,'116a02532db461f91386a5b20f942ff2c8d4de7341e21b55caafc3d7b25f49a1');
const base=8+Number(raw.readBigUInt64LE()),head=JSON.parse(raw.subarray(8,base)),expected={Attention:24,Embedding:1,Feedforward:24,Norm:26,Output:1};let roles={},groups={},seen=0,samples=0;
function half(b){const p=b>>15?-1:1,e=(b>>10)&31,m=b&1023;if(e===31)return m?NaN:p*Infinity;return p*(e?1+m/1024:m/1024)*Math.pow(2,(e||1)-15)}
for(const [name,d]of Object.entries(head)){if(name==='__metadata__')continue;const parts=name.split('.');let ordinal=null,scope='Non-layer',role;
 if(parts[0]==='gpt_neox'&&parts[1]==='layers'){ordinal=Number(parts[2]);scope='Language layer';assert(Number.isInteger(ordinal)&&ordinal>=0&&ordinal<6);role=parts[3]==='attention'?'Attention':parts[3]==='mlp'?'Feedforward':'Norm';assert(['attention','mlp','input_layernorm','post_attention_layernorm'].includes(parts[3]));}
 else if(name==='gpt_neox.embed_in.weight')role='Embedding';else if(name==='embed_out.weight')role='Output';else if(parts[1]==='final_layer_norm')role='Norm';else throw Error('Unexpected original name '+name);
 let result=JSON.parse(execFileSync(exe,['--inspect',file,name],{maxBuffer:2e6})),s=result.selection;
 assert.equal(result.tensorCount,76);assert.equal(result.representedLayers,6);assert.deepEqual(result.roles,expected);assert.equal(result.inference,false);
 assert.equal(s.name,name);assert.equal(s.role,role);assert.equal(s.scope,scope);assert.equal(s.blockOrdinal,ordinal);assert.deepEqual(s.dimensions,d.shape.map(String));assert.equal(s.dtype,d.dtype);assert.equal(s.dtype,'F16');assert.equal(+s.offset,base+d.data_offsets[0]);assert.equal(+s.bytes,d.data_offsets[1]-d.data_offsets[0]);
 const values=Array.from({length:16},(_,j)=>half(raw.readUInt16LE(base+d.data_offsets[0]+2*j)));values.forEach((v,j)=>assert(v===s.prefix[j]||(!Number.isFinite(v)&&s.prefix[j]===null),name+' '+j));
 seen++;samples+=values.length;roles[role]=(roles[role]||0)+1;if(ordinal!==null){groups[ordinal]??={};groups[ordinal][role]=(groups[ordinal][role]||0)+1;}
}
for(const g of Object.values(groups))assert.deepEqual(g,{Attention:4,Norm:4,Feedforward:4});
console.log(JSON.stringify({schema:'weightlab.neox-real-atlas-qa/1',sourceRevision:'94f7c35d5e9f2e9bac8ca839329f505b4d007d5d',sourceSHA256:hash,fileBytes:raw.length,checkedDescriptors:seen,checkedPhysicalF16Values:samples,layerGroups:groups,roles,scope:'One original Pythia-14m GPT-NeoX SafeTensors file, no inferred execution graph or editing.'},null,2));
