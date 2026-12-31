import { encodeNodeProto, encodeTensorProto } from '../../../src/core/formats/formatsCodec.js';
const wire=(n:number):Uint8Array=>{const a=[];do{const b=n&127;n>>>=7;a.push(b|(n?128:0));}while(n);return Uint8Array.from(a);};
const cat=(...u:Uint8Array[])=>{const a=new Uint8Array(u.reduce((n,x)=>n+x.length,0));let o=0;for(const x of u){a.set(x,o);o+=x.length;}return a;};
const field=(tag:number,p:Uint8Array)=>cat(wire(tag*8+2),wire(p.length),p);
const integer=(tag:number,n:number)=>cat(wire(tag*8),wire(n));
const string=(tag:number,s:string)=>field(tag,new TextEncoder().encode(s));
const info=(name:string)=>field(1,new TextEncoder().encode(name));
export function declaredFixture(includeNodes=true):Uint8Array {
  const specs=[{name:'seed',opType:'Add',inputs:['X','W'],outputs:['A']},{name:'left',opType:'Relu',inputs:['A'],outputs:['B']},{name:'right',opType:'Neg',inputs:['A'],outputs:['C']},{name:'join',opType:'Add',inputs:['B','C'],outputs:['O']},{name:'independent',opType:'Identity',inputs:['X'],outputs:['Z']}];
  const initializer=new Uint8Array(8),v=new DataView(initializer.buffer);v.setFloat32(0,1,true);v.setFloat32(4,2,true);
  const type=field(2,field(1,cat(integer(1,1),field(2,field(1,integer(1,2)))))); // ValueInfo TypeProto tensor F32[2]
  const typed=(name:string)=>cat(info(name),type);
  const graph=cat(...(includeNodes?specs.map(n=>field(1,encodeNodeProto(n))):[]),string(2,'diamond'),field(5,encodeTensorProto({name:'W',dtype:'F32',logicalShape:[2],rawBytes:initializer})),...(includeNodes?[field(11,typed('X')),field(12,typed('O')),field(12,typed('Z'))]:[field(12,typed('W'))]));
  return cat(integer(1,8),field(7,graph),field(8,integer(2,13)));
}
