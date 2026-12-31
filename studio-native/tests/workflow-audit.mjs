// Optional maintainer tool. The Studio application itself has no Node dependency.
// node tests/workflow-audit.mjs CONSOLE_BINARY --render | [--package PACKAGE_DATA_ROOT] [--fixtures DIRECTORY]
import fs from 'node:fs';import path from 'node:path';import os from 'node:os';import crypto from 'node:crypto';
import {fileURLToPath} from 'node:url';import {spawnSync} from 'node:child_process';import assert from 'node:assert/strict';
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..'),app=path.resolve(process.argv[2]||''),opts=process.argv.slice(3);if(!fs.existsSync(app)||!fs.statSync(app).isFile())throw Error('Pass the actual native console binary');
const env={...process.env};for(const k of ['DISPLAY','WAYLAND_DISPLAY','QT_QPA_PLATFORM'])delete env[k];
const run=(a,status=0)=>{let r=spawnSync(app,a,{env,encoding:'utf8',timeout:40000,maxBuffer:8e6});if(r.error)throw r.error;assert.equal(r.status,status,`${a[0]}: ${r.stderr}`);return r.stdout;};
const catalog=JSON.parse(run(['--workflow-guide','--json'])),raw=fs.readFileSync(path.join(root,'src/main.cpp'),'utf8'),gui=fs.readFileSync(path.join(root,'src/views/app/action-picker.inc'),'utf8');
assert.equal(catalog.schema,'weightlab.workflow-directory/1');const rows=catalog.workflows,by=new Map(rows.map(w=>[w.command,w]));assert.equal(rows.length,by.size);
const direct=new Set([...raw.matchAll(/QByteArray\(argv\[1\]\)\s*==\s*"(--[^"]+)"/g)].map(x=>x[1]));
const optsInParser=[...raw.matchAll(/parser\.addOption\(\{(?:\{"o","([^"]+)"\}|"([^"]+)")/g)].map(x=>'--'+(x[1]||x[2]));
for(const s of optsInParser)if(s!=='--proof-dir')direct.add(s);
assert.deepEqual([...by.keys()].sort(),[...direct].sort());const allHelp=run(['--help']);
const sections=['# Native workflow reference','','This file is generated from the native executable’s embedded workflow directory. Use `weightlab-studio --help COMMAND` or Ctrl+K → **Browse offline workflow guide** before opening a file. Neither looking up an entry nor copying its template runs it. Replace placeholders with your own paths.','','[Run and receipt guide](RUN-LEDGER.md) · [Installation](INSTALLING.md)','','Windows: use `weightlab-studio.exe` for the console and `WeightLabStudio.exe` for the GUI. Linux: `weightlab-studio`.'];
let cat='';for(const w of rows){assert(w.category in catalog.categories&&w.title&&w.receipt&&w.limits);assert.match(w.guide,/^docs\/[A-Z0-9-]+\.md$/);assert(fs.statSync(path.join(root,w.guide)).isFile());if(w.gui)assert(gui.includes('"'+w.gui+'"'),w.gui);assert(allHelp.includes(w.command));let single=run(['--help',w.command]);for(let field of ['command','arguments','receipt','limits','guide'])assert(single.includes(w[field]),w.command+' '+field);
 if(cat!==w.category){cat=w.category;sections.push('','## '+catalog.categories[cat]);}sections.push('','### '+w.title,'','    weightlab-studio '+w.command+' '+w.arguments,'','**Result:** '+w.receipt,'','**Limit:** '+w.limits,'','**In Studio:** '+(w.gui||'Console-only QA')+'. [Offline guide]('+path.basename(w.guide)+').');}
const reference=sections.join('\n')+'\n';if(opts.length===1&&opts[0]==='--render'){process.stdout.write(reference);process.exit(0);}
let pkg='',fixtures='';for(let i=0;i<opts.length;i+=2){if(!opts[i+1])throw Error('Option needs a directory');if(opts[i]==='--package')pkg=path.resolve(opts[i+1]);else if(opts[i]==='--fixtures')fixtures=path.resolve(opts[i+1]);else throw Error('Unknown argument: '+opts[i]);}
assert.equal(fs.readFileSync(path.join(root,'docs/COMMANDS.md'),'utf8'),reference,'Printed reference drifted from executable; render and review it');
const digest=b=>crypto.createHash('sha256').update(b).digest('hex');const sig=p=>digest(fs.readFileSync(p));
const docs=fs.readdirSync(path.join(root,'docs')).filter(x=>x.endsWith('.md')||/^QA-[A-Z0-9-]+\.json$/.test(x)).sort();
let manifest=fs.readFileSync(path.join(root,'packaging/GUIDE-FILES.txt'),'utf8').trim().split(/\r?\n/);assert.deepEqual(manifest,[...docs].sort());
const guides=['README.md',...docs.map(x=>'docs/'+x)],md=guides.filter(f=>f.endsWith('.md'));let links=0;
function checkTree(dir){for(let f of guides){let src=fs.readFileSync(path.join(dir,f));assert.equal(digest(src),sig(path.join(root,f)),f);if(!f.endsWith('.md')){JSON.parse(src);continue;}
for(let m of src.toString().matchAll(/\]\(([^)#\s]+)(?:#[^)]*)?\)/g)){let link=m[1];if(/^[a-z]+:/i.test(link))continue;const local=path.posix.normalize(path.posix.join(path.posix.dirname(f),link));assert(guides.includes(local),f+' -> '+link);assert(fs.statSync(path.join(dir,local)).isFile());if(dir===root)links++;}}}
checkTree(root);if(pkg)checkTree(pkg);
run(['--help','--not-a-studio-workflow'],2);run(['--workflow-guide','--bogus'],2);
const directOnly=[...direct].filter(k=>!optsInParser.includes(k));for(const k of directOnly){const q=spawnSync(app,[k],{env,encoding:'utf8',timeout:4500});assert.equal(q.status,2,k+': '+q.stderr);assert(q.stderr.includes(k),k+': missing actionable usage');}
let controls=[];if(fixtures){
  const t=fs.mkdtempSync(path.join(os.tmpdir(),'wl-guide-'));try{
    const file=(name)=>path.join(fixtures,name),small=file('small.safetensors'),binding=file('small.binding.json'),moex=file('small-e0.moex'),baseline=[sig(small),sig(binding),sig(moex)];
    const json=(args)=>JSON.parse(run(args));const summary=json(['--inspect',small]);assert.equal(summary.schema,'weightlab.atlas-summary/1');controls.push('inspect stored metadata');
    const assessment=json(['--assess-exact-width',moex,'7']);assert.equal(assessment.canStage,false);controls.push('assessment without target or writes');
    assert.equal(json(['--plan-transfer',moex,small,binding,'1']).allowed,true);controls.push('witnessed plan without output');
    const out=path.join(t,'new.moex');let exportResult=json(['--export-expert',small,binding,'0',out]);assert.equal(sig(out),exportResult.sha256);assert.equal(sig(out),sig(moex));run(['--export-expert',small,binding,'0',out],1);assert.equal(sig(out),exportResult.sha256);controls.push('new archive, unchanged existing destination');
    const st=path.join(t,'exchange.safetensors'),back=path.join(t,'restored.moex');assert.equal(json(['--bridge-expert',out,st]).schema,'weightlab.expert-interchange-receipt/1');json(['--bridge-expert',st,back]);assert.equal(sig(back),sig(out));controls.push('container exchange and restore');
    const plan=json(['--plan-router-redirect',small,binding,'0','1']);let target=path.join(t,'router.safetensors');assert.equal(plan.schema,'weightlab.router-redirect/1');let receipt=json(['--apply-router-redirect',small,binding,'0','1',plan.reviewSHA256,target]);assert.equal(receipt.outputSHA256,sig(target));assert.deepEqual([sig(small),sig(binding),sig(moex)],baseline);controls.push('reviewed router write, original hashes unchanged');
  }finally{fs.rmSync(t,{recursive:true,force:true});}}
console.log(JSON.stringify({schema:'weightlab.workflow-audit/1',checkedAtUTC:new Date().toISOString(),executableSHA256:sig(app),platform:process.platform,workflows:rows.length,directCLIArityChecked:directOnly.length,documentedGuiSwitches:optsInParser,sourceGuideFiles:guides.length,verifiedRelativeLinks:links,packageGuideTreeCompared:Boolean(pkg),actualSyntheticWorkflows:controls,training:false,scope:'Entry-point coverage, offline directory/guide coverage and the listed synthetic operations only. Not a replay of all scientific workflows or every historical run.'},null,2));
