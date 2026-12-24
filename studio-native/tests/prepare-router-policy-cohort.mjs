// Offline optional independent data preparation. No model run, no downloads or Python.
// QA_NPM_DIR WIKITEXT_TEST.parquet TOKENIZER.json TOKENIZER_CONFIG.json NEW_MANIFEST.json
import fs from 'node:fs';import path from 'node:path';import crypto from 'node:crypto';import assert from 'node:assert/strict';import {pathToFileURL} from 'node:url';
const [modules,parquet,tjson,tconfig,output]=process.argv.slice(2);if(!output||fs.existsSync(output))throw Error('QA_NPM_DIR PINNED_PARQUET TOKENIZER.json TOKENIZER_CONFIG.json NEW_MANIFEST.json');
const h=b=>crypto.createHash('sha256').update(b).digest('hex'),pin=(file,sha)=>{let x=fs.readFileSync(file);assert.equal(h(x),sha);return x;};
let versions=[['hyparquet','1.35.3','sha512-iBBq9l7g5oVRDO7y9x0/Sst8/hcH3NSNuJ2lsIiDDasi3eRFsKK89pjv6gDjZSShWsHjdH7MW0HjtqvXZyRWRQ=='],['@huggingface/tokenizers','0.3.0','sha512-QcDF5ptcpX7hy2UBY2cMfNXnixwlvnIfEb8KQQU+UrrpPJZ9DCCuD5aBYfhrAQB0Q/IL7R3aOOXKoCWEUUJkUA==']];
const lock=JSON.parse(fs.readFileSync(path.join(modules,'package-lock.json'))).packages;for(const [n,v,i] of versions){assert.equal(lock['node_modules/'+n].version,v);assert.equal(lock['node_modules/'+n].integrity,i);}
const imp=p=>import(pathToFileURL(path.resolve(modules,'node_modules',p)).href);
const {parquetReadObjects,asyncBufferFromFile}=await imp('hyparquet/src/node.js');const {Tokenizer}=await imp('@huggingface/tokenizers/dist/tokenizers.mjs');
const dataSha='5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91',tokenSha='d3b4df07a0ce3940b15c77e2ea17ab5627ca0c4bf982d2eb37966aea0a81c918',cfgSha='0764d3ae3830187f63cfe568c754d99900fed85fc9d071e6cfe2add9f555b6bb';
pin(parquet,dataSha);const tok=new Tokenizer(JSON.parse(pin(tjson,tokenSha)),JSON.parse(pin(tconfig,cfgSha)));const rows=await parquetReadObjects({file:await asyncBufferFromFile(parquet),columns:['text']});
const articles=[];let title='',body=[];function end(){if(title)articles.push([title,body.join('').trim()]);}
for(const {text} of rows){let m=/^\s*=\s*([^=\n]+?)\s*=\s*$/u.exec(text);if(m){end();title=m[1];body=[];}else if(title)body.push(text);}end();
const groups=[],seenNames=new Set,seenPrefixes=new Set;
for(const [name,text] of articles){let key=name.trim().split(/\s+/u).join(' ').toLowerCase();if(seenNames.has(key))continue;let ids=tok.encode([...text].slice(0,16384).join(''),{add_special_tokens:false}).ids.slice(0,64);if(ids.length<64)continue;
 let sampleSHA256=h(JSON.stringify(ids));if(seenPrefixes.has(sampleSHA256))continue;seenNames.add(key);seenPrefixes.add(sampleSHA256);groups.push({eligibleOrdinal:groups.length+1,articleSHA256:h(key),sixtyFourIdPrefixSHA256:sampleSHA256,priorScoring:ids.slice(0,4),newScoring:ids.slice(4,8)});}
assert.equal(groups.length,61);
const combined=gs=>h(gs.map(g=>g.articleSHA256+' '+g.sixtyFourIdPrefixSHA256).sort().join('\n'));
const first=groups.slice(0,24),second=groups.slice(24,48),last=groups.slice(48);
assert.equal(combined(first),'002b212d239fcda36b030cd66af646125377c511d77173333587f46c689e2ce9');
assert.equal(combined(second),"012c51dbaf86516c0d2c1311950f1e37f6a4dcabbeb72718de8784d97addbca8");
assert.equal(combined(last),'f5b274a10e1b346e1eaab644dda61b327c7b396cb68b3a9a915ef15e9070fca6');
const idsHash=h(JSON.stringify(last.map(g=>g.newScoring)));assert.equal(idsHash,'658925a6d98bcb593e02bb74f8fc59361a5c9127a8f92081815eb731819a0935');
const prior=new Set(groups.slice(0,48).map(g=>JSON.stringify(g.priorScoring)));assert.equal(new Set(last.map(g=>JSON.stringify(g.newScoring))).size,13);for(const g of last)assert(!prior.has(JSON.stringify(g.newScoring)));
const clean=last.map(g=>({eligibleOrdinal:g.eligibleOrdinal,articleSHA256:g.articleSHA256,sixtyFourIdPrefixSHA256:g.sixtyFourIdPrefixSHA256,tokenIds:g.newScoring}));
const manifest={schema:'weightlab.router-policy-article-inputs/1',datasetRevision:'b08601e04326c79dfdd32d625aee71d232d685c3',datasetSHA256:dataSha,receiverTokenizerRevision:'408b6e90baab8cf24f4aa9f8e19703ffa0a53b29',tokenizerJSONSHA256:tokenSha,tokenizerConfigSHA256:cfgSha,addSpecialTokens:false,bodyWindowZeroBased:[4,8],priorSetSHA256:[combined(first),combined(second)],selectedArticleSetSHA256:combined(last),orderedInputArraysSHA256:idsHash,eligibleArticles:61,groups:clean,policy:{receiverLayer:0,slot:0,scoreOffset:Math.LN2,search:false},inclusion:'All remaining eligible articles 49–61, one fixed four-ID window each, passed alone with no prior context. No article selected on model outcomes or on expert exposure.',primary:'Even-offset minus original-offset and odd-offset minus original-offset. Each article contributes equally via its three known target NLLs; negative is lower.',secondary:'Original-offset minus original, and each same-policy foreign effect under offset minus its same-policy foreign effect under natural routing.',resampling:{unit:'whole article paired across all contrasts',draws:20000,seed:20261224,algorithm:'xorshift32 nonzero states, rejection above floor((2^32-1)/13)*13, inclusive; linear 2.5/97.5 percentiles'},limits:'13 short, descriptive units on familiar public data; no pretraining-holdout, generalization, selected-winning-map or durable model edit claim.'};
const b=Buffer.from(JSON.stringify(manifest,null,2)+'\n');fs.writeFileSync(output,b,{flag:'wx'});console.log(JSON.stringify({manifestSHA256:h(b),articleCount:clean.length,orderedFourIdArrays:idsHash,selectedArticleSetSHA256:combined(last)}));
