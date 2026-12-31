// Optional maintainer audit. Never removes anything. Node is not a Studio runtime dependency.
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {execFileSync} from 'node:child_process';
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..'), read=f=>fs.readFileSync(path.join(root,f),'utf8');
const code=fs.readdirSync(path.join(root,'src'),{recursive:true}).filter(x=>/\.(?:cpp|hpp|inc)$/.test(x)).map(x=>'src/'+x.split(path.sep).join('/')).sort();
const known=new Set(code),reachable=new Set(),cmake=read('CMakeLists.txt'),entryText=cmake.match(/add_library\(weightlab-objects\s+OBJECT\s+([^)]*)\)/s);
if(!entryText)throw Error('Cannot locate native object-library roots.');
const roots=entryText[1].trim().split(/\s+/),edges=[];
function visit(f){if(reachable.has(f))return;if(!known.has(f))throw Error('Unrecognized native translation unit: '+f);reachable.add(f);
    for(const m of read(f).matchAll(/^\s*#\s*include\s*"([^"]+)"/gm)){const local=path.posix.normalize(path.posix.join(path.posix.dirname(f),m[1]));if(!known.has(local))throw Error('Unresolved local include: '+f+' → '+local);edges.push([f,local]);visit(local);}}
roots.forEach(visit);
const directCLI=[...new Set([...read('src/main.cpp').matchAll(/QByteArray\(argv\[1\]\)\s*==\s*"(--[^"]+)"/g)].map(m=>m[1]))].sort();
const docs=['README.md',...fs.readdirSync(path.join(root,'docs')).filter(x=>x.endsWith('.md')).map(x=>'docs/'+x)].map(read).join('\n');
const qaCpp=fs.readdirSync(path.join(root,'tests')).filter(s=>s.endsWith('.cpp'));
const orphan=code.filter(s=>!reachable.has(s));
const report={scope:'Literal include graph for native application sources and directly dispatched CLI labels. Not branch coverage, proof of all code reachability or a Windows execution result.',
    translationUnits:roots,nativeSourceFiles:code.length,reachableSourceFiles:reachable.size,literalIncludeEdges:edges.length,unreferencedSourceFiles:orphan,
    optionalStandaloneCppWitnesses:qaCpp.length,directCLI,directCLIWithNoMarkdownGuide:directCLI.filter(s=>!docs.includes(s)),
    windowsGuiLauncherUsesSameObjectTarget:/add_executable\(WeightLabStudio\s+WIN32\s+\$<TARGET_OBJECTS:weightlab-objects>\)/.test(cmake)};
if(process.argv.length===4){
    const log=fs.readFileSync(process.argv[2],'utf8'),bin=process.argv[3];
    const kept=new Set(execFileSync('nm',['--defined-only',bin],{encoding:'utf8',maxBuffer:16e6}).trim().split('\n').map(x=>x.trim().split(/\s+/).at(-1)));
    const perName=new Map();let removed=0;for(const l of log.split('\n')){const m=l.match(/removing unused section '.text\.(_Z[^\[']+)(?:\[|')/);if(!m)continue;removed++;perName.set(m[1],1+(perName.get(m[1])||0));}
    if(!removed)throw Error('No GNU linker section removal records found; do not infer zero dead code.');
    const unique=[...perName.keys()],demangled=execFileSync('c++filt',{input:unique.join('\n'),encoding:'utf8',maxBuffer:16e6}).trimEnd().split('\n');
    report.linuxLink={removedMangledFunctionSections:removed,uniqueMangledNames:unique.length,namesRetainedElsewhereInLinkedExecutable:unique.filter(n=>kept.has(n)).length,
        nonRetainedProjectCandidates:unique.flatMap((n,i)=>!kept.has(n)&&/^(?:wl::|\(anonymous namespace\)::)/.test(demangled[i])?[demangled[i]]:[]),
        interpretation:'Discarded object sections with the same name retained elsewhere are not dead source. Missing functions require investigation, and unused inline definitions may never be emitted. External QA/virtual slots/OS-only entry points remain separate.'};
}else if(process.argv.length!==2)throw Error('Usage: node tests/native-reachability.mjs [GNU_LINK_LOG UNSTRIPPED_EXECUTABLE]');
console.log(JSON.stringify(report,null,2));if(orphan.length||!report.windowsGuiLauncherUsesSameObjectTarget)process.exitCode=1;
