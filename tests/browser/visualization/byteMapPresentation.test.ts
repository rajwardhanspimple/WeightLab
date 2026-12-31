import test from 'node:test';
import assert from 'node:assert/strict';
import {byteMapPresentation,byteMapSegmentLabel,byteMapOverviewLabel} from '../../../src/components/inspection/byteMapPresentation';

// Pure view metadata fixtures; no model, archive or source reader is called.
const segment={label:'stored tensor (shard-02)',byteOffset:0x100038,byteLength:18};
test('known single-file GGUF and SafeTensors maps describe declared file positions and exact extent',()=>{
 for(const p of [byteMapPresentation('gguf','GGUF v3',1,false),byteMapPresentation('safetensors','SafeTensors v1',0,false),byteMapPresentation('safetensors','SafeTensors v1 (1 shards)',1,false)]){
  assert.equal(p.kind,'file');
  assert.equal(byteMapSegmentLabel(p,segment),'stored tensor (shard-02) · Declared file offset 0x100038 · Declared segment extent 18 B');
  assert.equal(byteMapOverviewLabel(p,57,19077344),'57 segments · Reported file size 19,077,344 B');
  assert.match(p.detail,/does not establish contiguous coverage or resident payload/);
 }
});
test('multi-file and live catalog offsets remain virtual, not physical shard addresses',()=>{
 const shards=byteMapPresentation('safetensors','SafeTensors v1 (2 shards)',2,false);
 assert.equal(shards.kind,'shards');assert.match(shards.detail,/not a single physical file address space/);
 assert.equal(byteMapSegmentLabel(shards,segment),'stored tensor (shard-02) · Virtual concatenated shard offset 0x100038 · Declared segment extent 18 B');
 assert.equal(byteMapOverviewLabel(shards,3,2000000),'3 segments · Combined file sizes 2,000,000 B');
 const catalog=byteMapPresentation('safetensors','SafeTensors · Live HF',0,false);
 assert.equal(catalog.kind,'catalog');
 assert.match(catalog.detail,/provisional or placeholders/);
 assert.equal(byteMapSegmentLabel(catalog,{...segment,byteLength:1}),'stored tensor (shard-02) · Virtual catalog offset 0x100038 · Catalog segment extent 1 B');
 assert.match(byteMapOverviewLabel(catalog,3,1),/Reported catalog size 1 B/);
});
test('synthetic fixture, derived snapshot, v1 archive and unknown origin stay separate',()=>{
 const fixture=byteMapPresentation('gguf','GGUF v3',1,true);
 assert.equal(fixture.kind,'fixture');assert.match(fixture.detail,/no original file coordinates/);
 assert.match(byteMapSegmentLabel(fixture,segment),/Virtual fixture offset/);
 const snapshot=byteMapPresentation('wmap','WMAP v1',0,false);
 assert.equal(snapshot.kind,'snapshot');assert.match(snapshot.detail,/not original model tensor bytes/);
 assert.match(byteMapSegmentLabel(snapshot,segment),/Snapshot-file offset/);
 const archive=byteMapPresentation('moex','MOEX v1 (archive-only)',0,false);
 assert.equal(archive.kind,'archive');assert.match(archive.detail,/not authenticated original-source positions/);
 assert.match(byteMapSegmentLabel(archive,segment),/Archive-file offset/);
 for(const p of [byteMapPresentation('safetensors','Unrecognized version',0,false),byteMapPresentation('safetensors','SafeTensors v1',2,false),byteMapPresentation('gguf','GGUF v3',2,false),byteMapPresentation('gguf','GGUF v1',1,false),byteMapPresentation('safetensors','SafeTensors v1 (3 shards)',2,false),byteMapPresentation('wmap','WMAP v3',0,false),byteMapPresentation('moex','MOEX v6',0,false),byteMapPresentation('onnx','ONNX IR v9',0,false)]){
  assert.equal(p.kind,'declared');
  assert.match(p.detail,/Coordinate origin and full coverage are not established/);
  assert.match(byteMapSegmentLabel(p,segment),/Declared map offset/);
 }
});
test('label rendering preserves observed exact integer metadata, or explicitly marks unrepresentable display fields',()=>{
 const p=byteMapPresentation('gguf','GGUF v3',1,false);
 assert.match(byteMapSegmentLabel(p,{...segment,byteOffset:Number.MAX_SAFE_INTEGER,byteLength:0}),/0x1FFFFFFFFFFFFF · Declared segment extent 0 B/);
 assert.match(byteMapSegmentLabel(p,{...segment,byteOffset:Number.MAX_SAFE_INTEGER+1,byteLength:-1}),/Unavailable exact offset · Declared segment extent Unavailable exact size/);
 assert.match(byteMapOverviewLabel(p,1,NaN),/Unavailable exact size/);
});
