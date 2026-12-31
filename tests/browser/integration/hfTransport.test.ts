import test from 'node:test';
import assert from 'node:assert/strict';
import { fetchHfRedirects, readExactRange, readBoundedBody, readBoundedRangePrefix } from '../../../src/core/huggingface/hfTransport.js';
const enc = new TextEncoder();
test('strict 206 never accepts full, wrong, stale, truncated, encoded or oversized response',async()=>{
  const make=(status:number,range:string,body:string,extra:Record<string,string>={})=>new Response(enc.encode(body),{status,headers:{"content-range":range,...extra}});
  assert.deepEqual((await readExactRange(make(206,"bytes 2-4/9","abc"),2,5,9)).bytes,enc.encode("abc"));
  for (const r of [make(200,"bytes 2-4/9","abc"),make(206,"bytes 1-3/9","abc"),make(206,"bytes 2-4/10","abc"),make(206,"bytes 2-4/9","ab"),make(206,"bytes 2-4/9","abcd"),make(206,"bytes 2-4/9","abc",{"content-encoding":"gzip"})])
    await assert.rejects(()=>readExactRange(r,2,5,9));
  await assert.rejects(()=>readBoundedBody(new Response("abcdef"),3));
  await assert.rejects(()=>readBoundedBody(new Response("abc",{headers:{"content-length":"6"}}),3));
});
test('readBoundedRangePrefix accepts clamped and full prefixes and rejects mismatched, truncated, HTTP 200, or encoded responses', async () => {
  const make = (status: number, range: string, length: number, extra: Record<string, string> = {}) =>
    new Response(new Uint8Array(length).fill(0x5a), { status, headers: { 'content-range': range, ...extra } });

  const clamped = await readBoundedRangePrefix(make(206, 'bytes 0-4095/4096', 4096), 65535);
  assert.equal(clamped.bytes.byteLength, 4096);
  assert.equal(clamped.total, 4096);

  const fullProbe = await readBoundedRangePrefix(
    make(206, 'bytes 0-65535/131072', 65536, { 'content-encoding': 'identity' }),
    65535,
  );
  assert.equal(fullProbe.bytes.byteLength, 65536);
  assert.equal(fullProbe.total, 131072);

  for (const bad of [
    make(200, 'bytes 0-4095/4096', 4096),
    make(206, 'bytes 1-4095/4096', 4095),
    make(206, 'bytes 0-1023/4096', 1024),
    make(206, 'bytes 0-6/7', 7),
    make(206, 'bytes 0-4095/4096', 4095),
    make(206, 'bytes 0-4095/4096', 4097),
    make(206, 'bytes 0-4095/4096', 4096, { 'content-encoding': 'gzip' }),
  ]) {
    await assert.rejects(() => readBoundedRangePrefix(bad, 65535));
  }
});
test('redirect credentials only reach official origin, invalid destination refused before fetch',async()=>{
  const signal=AbortSignal.timeout(1000);let calls:string[]=[];
  const r=await fetchHfRedirects("https://huggingface.co/a/b/resolve/abc/model.safetensors",{Authorization:"Bearer synthetic-test-token",Range:"bytes=0-7"},signal,async(url,init)=>{
    calls.push(url);
    assert.equal(init?.redirect,"manual");
    const h=new Headers(init?.headers);assert.equal(h.get("range"),"bytes=0-7");
    if(calls.length===1){assert.equal(h.get("authorization"),"Bearer synthetic-test-token");return new Response(null,{status:302,headers:{location:"https://cas-bridge.xethub.hf.co/example"}});}
    assert.equal(h.has("authorization"),false);return new Response("12345678",{status:206,headers:{"content-range":"bytes 0-7/100"}});
  });
  assert.equal((await readExactRange(r,0,8)).bytes.length,8);
  assert.equal(calls.length,2);
  for(const bad of ["http://huggingface.co/unsafe","https://127.0.0.1/a","https://evil.example/a","https://huggingface.co:1234/a","https://user@huggingface.co/a"]){
    let n=0;await assert.rejects(()=>fetchHfRedirects("https://huggingface.co/a/b",{},signal,async()=>{n++;return new Response(null,{status:302,headers:{location:bad}});}));assert.equal(n,1);
  }
});
test('live browser rejects equal-length but wrong actual physical descriptor',async()=>{
  const {fetchLiveTensorRange}=await import('../../../src/core/huggingface/hfLiveLoader.js');
  const old=globalThis.fetch;
  const rev='1'.repeat(40);
  try {
    for(const [dtype,shape,total,ok] of [['F32','[2,3]','24',true],['BF16','[2,6]','24',false],['F32','[3,2]','24',false],['F32','[2,3]','28',false]] as const){
      globalThis.fetch=async (input)=>{
        assert.ok(String(input).includes('revision='+rev));
        return new Response(new Uint8Array(8),{status:200,headers:{'content-type':'application/octet-stream','X-Tensor-Dtype':dtype,'X-Tensor-Shape':shape,'X-Tensor-Bytes':total}});
      };
      const operation=()=>fetchLiveTensorRange('mock/repo','layer.weight',0,8,rev,{dtype:'F32',shape:[2,3],totalBytes:24});
      if(ok)assert.equal((await operation()).length,8);else await assert.rejects(operation,/descriptor differs/);
    }
  }finally{globalThis.fetch=old;}
});
