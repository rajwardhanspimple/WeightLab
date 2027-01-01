import {donors} from './expertPatch';

export const models = {
  ...donors,
  granite:{name:'Granite 3.1 1B A400M Instruct',repo:'ibm-granite/granite-3.1-1b-a400m-instruct',rev:'0da7a48b0276d500ce5922fd2b33944091fc6c09',layers:24,experts:32,hidden:1024,inner:512},
  olmoe:{name:'OLMoE 1B-7B',repo:'allenai/OLMoE-1B-7B-0924',rev:'6d84c48581ece794365f2b8e9cfb043c68ade9c5',layers:16,experts:64,hidden:2048,inner:1024},
  custom:{name:'Other checkpoint…',repo:'',rev:'',layers:65536,experts:65536,hidden:0,inner:0},
};
export type ModelKey=keyof typeof models;
export const format=(k:ModelKey)=>k==='custom'?'':k==='granite'||k==='olmoe'?'BF16':'NVFP4';
export const hub=(s:string)=>/^hf:\/\/[a-zA-Z0-9][\w.-]*\/[a-zA-Z0-9][\w.-]*@[0-9a-f]{40}$/.test(s);
export function checkpoint(s:string){
  return hub(s)||/^[\w./:\\][\w./:\\ +@-]*$/.test(s)&&!s.includes('://');
}
export function pairArgs(source:string,target:string,layer:number,expert:number,targetLayer:number,slot:number){
  const quote=(s:string)=>s.includes(' ')?'"'+s+'"':s;
  const donor=source.endsWith('.moex')?'':' --layer '+layer+' --expert '+expert;
  return '--source '+quote(source)+donor+' --target '+quote(target)+' --target-layer '+targetLayer+' --slot '+slot;
}
