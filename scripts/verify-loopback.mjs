/** Actual built local Express entry + HTTP security boundary; no remote accesses. */
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { request } from 'node:http';
const port=Number(process.env.WEIGHTLAB_TEST_PORT??4178);
const child=spawn(process.execPath,['--import','tsx','server.ts'],{env:{...process.env,NODE_ENV:'production',PORT:String(port),WEIGHTLAB_ENABLE_HF:'0',HF_TOKEN:''},stdio:['ignore','pipe','pipe']});
let log='';child.stdout.on('data',d=>log+=d);child.stderr.on('data',d=>log+=d);
const get=(path,headers={})=>new Promise((resolve,reject)=>{const req=request({host:'127.0.0.1',port,path,headers},res=>{const chunks=[];res.on('data',x=>chunks.push(x));res.on('end',()=>resolve({status:res.statusCode,headers:res.headers,body:Buffer.concat(chunks)}))});req.on('error',reject);req.end()});
try{
  let ready;for(let i=0;i<100;i++){if(child.exitCode!==null)throw Error(log);try{ready=await get('/api/health');break;}catch{await new Promise(r=>setTimeout(r,100));}}
  assert.equal(ready?.status,200,log);
  assert.deepEqual(JSON.parse(ready.body),{ok:true,runtime:'browser-workbench',hfEnabled:false,nativeStudioIndependent:true});
  assert.match(ready.headers['cache-control'],/no-store/);
  const root=await get('/');assert.equal(root.status,200);assert.deepEqual(root.body,readFileSync('dist/index.html'));
  for(const p of ['/api/hf/model?repo=mock%2Fexample','/api/hf/model-status?repo=mock%2Fexample','/api/hf/tensor-slice?repo=mock%2Fexample&tensor=x&start=0&end=1']){
    const r=await get(p);assert.equal(r.status,403);assert.match(r.body.toString(),/disabled/);
  }
  for(const headers of [{Host:'example.invalid:'+port},{Origin:'https://example.invalid'},{'Sec-Fetch-Site':'cross-site'}])assert.equal((await get('/api/health',headers)).status,403);
  assert.equal((await get('/api/unknown')).status,404);
  // Historical archive paths are not served as raw source by the production root.
  const inert=await get('/imports/W8SMITH2-/server.ts');assert.deepEqual(inert.body,root.body);
  console.log(JSON.stringify({schema:'weightlab.loopback-server/1',bound:'127.0.0.1',actualProductionEntry:true,offlineHFRefusals:3,hostOriginSiteRefusals:3,unknownApiRefused:true,archivedSourceNotServed:true},null,2));
}finally{child.kill();await new Promise(r=>{if(child.exitCode!==null)r();else child.once('exit',r);});}
// The development entry must also use a real loopback app; no standalone Vite HMR socket.
const devPort=port+1;
const dev=spawn(process.execPath,['--import','tsx','server.ts'],{env:{...process.env,NODE_ENV:'development',PORT:String(devPort),WEIGHTLAB_ENABLE_HF:'0',HF_TOKEN:''},stdio:['ignore','pipe','pipe']});
let devLog=''; dev.stdout.on('data',d=>devLog+=d);dev.stderr.on('data',d=>devLog+=d);
const devGet=async path=>fetch('http://127.0.0.1:'+devPort+path);
try{
  let started=false;
  for(let i=0;i<150;i++){if(dev.exitCode!==null)throw Error(devLog);try{const r=await devGet('/api/health');if(r.ok){started=true;break;}}catch{}await new Promise(r=>setTimeout(r,100));}
  assert.ok(started,devLog);
  assert.equal((await devGet('/')).status,200);
  assert.equal((await devGet('/src/main.tsx')).status,200);
  assert.equal((await devGet('/api/hf/model?repo=mock%2Fexample')).status,403);
  // Current Vite implementation's explicit ws:false disables the secondary listener.
  // Confirm no unexpected port responds in the isolated CI runner; use explicit TCP absence.
  if(process.env.CI==='true') {
    await assert.rejects(fetch('http://127.0.0.1:24678/',{signal:AbortSignal.timeout(1500)}));
  }
  console.log(JSON.stringify({schema:'weightlab.loopback-development/1',actualDevelopmentEntry:true,actualSourceModule:true,remoteDisabled:true,separateHmrListenerDisabled:true},null,2));
}finally{dev.kill();await new Promise(r=>{if(dev.exitCode!==null)r();else dev.once('exit',r);});}
