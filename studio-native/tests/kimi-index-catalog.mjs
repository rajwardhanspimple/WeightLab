// Optional QA, not a runtime/build dependency. Pass a local publisher index and native CLI report.
import fs from "node:fs";
import crypto from "node:crypto";
import assert from "node:assert/strict";
const [, , index, report] = process.argv;
if (!index || !report) throw Error("Usage: node tests/kimi-index-catalog.mjs INDEX NATIVE-REPORT.json");
const bytes=fs.readFileSync(index), raw=JSON.parse(bytes), actual=JSON.parse(fs.readFileSync(report,"utf8"));
const names=Object.keys(raw.weight_map).sort(), shards=new Set(), layers=new Map(), canonical=crypto.createHash("sha256");
for (const name of names) {
  const shard=raw.weight_map[name]; shards.add(shard); canonical.update(name+"\0"+shard+"\n");
  const match=/^language_model\.model\.layers\.(\d+)\./.exec(name);
  if (match) { const n=Number(match[1]); layers.set(n,(layers.get(n)||0)+1); }
}
const sha=crypto.createHash("sha256").update(bytes).digest("hex"), membership=canonical.digest("hex");
assert.equal(actual.schema,"weightlab.index-catalog/1");assert.equal(actual.indexSHA256,sha);
assert.equal(actual.membershipSHA256,membership);assert.equal(actual.namedTensors,names.length);
assert.deepEqual(actual.shards,[...shards].sort());assert.equal(actual.weightsRead,false);
assert.equal(actual.indexDeclaredBytes,String(raw.metadata.total_size));
assert.equal(actual.groups.reduce((n,g)=>n+g.names,0),names.length);
const groups=actual.groups.filter(g=>g.scope==="Language layer");
assert.equal(groups.length,layers.size);for(const g of groups) assert.equal(g.names,layers.get(g.ordinal));
const sel=actual.selection;assert.equal(sel.name,"language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_scale");
assert.equal(sel.shard,raw.weight_map[sel.name]);assert.equal(sel.nameDerivedRole,"Scale");assert.equal(sel.nameDerivedExpert,0);
assert.equal(sel.scopedGroup,"Language layer 1");
assert.equal(bytes.length,59776878);assert.equal(names.length,497340);assert.equal(shards.size,96);assert.equal(layers.size,93);
console.log(JSON.stringify({source:"moonshotai/Kimi-K3.1-Pro",revision:"80aff651e9b2d2f5b9f70f92a0a7a77054418e16",file:"model.safetensors.index.json",indexBytes:bytes.length,indexSHA256:sha,membershipSHA256:membership,namedTensors:names.length,shards:shards.size,matchedLanguageLayerGroups:layers.size,layer1Names:layers.get(1),indexDeclaredBytes:String(raw.metadata.total_size),selection:sel,scope:"Index-only membership and scoped name counts; no weights, tensor shape, inference or model editing verified."},null,2));
