import { existsSync } from 'node:fs';
import { spawn } from 'node:child_process';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root=fileURLToPath(new URL('../',import.meta.url));
const names=process.platform==='win32'?['build/Release/WeightLabStudio.exe','build/WeightLabStudio.exe']:['build/weightlab-studio'];
const candidate=names.map(p=>resolve(root,p)).find(existsSync);
if(!candidate){console.error('Build the native Studio first: bun run native:configure; bun run native:build');process.exit(1);}
const child=spawn(candidate,process.argv.slice(2),{cwd:root,stdio:'inherit',shell:false});
child.on('error',err=>{console.error(err.message);process.exitCode=1;});
child.on('exit',(code,signal)=>{process.exitCode=signal?1:(code??1);});
