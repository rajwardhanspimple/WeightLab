import type { GraphNode, GraphEdge, TensorRecord } from '../types';

export type StoredScope = 'Global' | 'Language layer' | 'Encoder block' | 'Decoder block' | 'Vision block' | 'Audio block' | 'Auxiliary' | 'Unknown scope';
export type StoredRole = 'Attention' | 'Feedforward' | 'Norm' | 'Embedding' | 'Output' | 'Router' | 'Expert' | 'Shared expert projection' | 'Shared gate' | 'Scale' | 'Other';
export interface StoredAtlasIdentity {
  name: string; scope: StoredScope; ordinal: number | null; role: StoredRole; groupKey: string; groupLabel: string;
}

/** Classify named physical groups only, not execution order, operators or edges. */
function storageScope(name:string): {scope:StoredScope;ordinal:number|null;unknownPrefix?:string} {
  let m=/^(?:model\.)?(encoder|decoder)\.(?:block|blocks|layers)\.(\d+)\./i.exec(name);
  if(m)return {scope:m[1].toLowerCase()==='encoder'?'Encoder block':'Decoder block',ordinal:Number(m[2])};
  m=/^(?:model\.)?(vision|visual|vision_tower|vision_model|audio|audio_tower)\.(?:encoder\.)?(?:block|blocks|layers)\.(\d+)\./i.exec(name);
  if(m)return {scope:m[1].toLowerCase().startsWith('audio')?'Audio block':'Vision block',ordinal:Number(m[2])};
  m=/^(?:model\.)?(mtp|engram|hyper_connection_mixer|ple)\.(?:layers|blocks)\.(\d+)\./i.exec(name);
  if(m)return {scope:'Auxiliary',ordinal:Number(m[2])};
  m=/^(?:model\.)?(?:language_model|text_model)\.(?:model\.)?(?:blk|layers|h)\.(\d+)\./i.exec(name)??/^(?:(?:model|gpt_neox|transformer)\.)?(?:blk|layers|h)\.(\d+)\./i.exec(name);
  if(m)return {scope:'Language layer',ordinal:Number(m[1])};
  // A named ordinal in an unknown tower does not prove language scope.
  m=/^(.+?)\.(?:blocks?|layers?)\.(\d+)\./i.exec(name);
  if(m)return {scope:'Unknown scope',ordinal:Number(m[2]),unknownPrefix:m[1]};
  if(/^(?:model\.)?(?:vision|visual|vision_tower|vision_model)\b/i.test(name))return {scope:'Vision block',ordinal:null};
  if(/^(?:model\.)?(?:audio|audio_tower)\b/i.test(name))return {scope:'Audio block',ordinal:null};
  if(/^(?:model\.)?(?:mtp|engram|hyper_connection_mixer|ple|multi_modal_projector|mm_projector)\b/i.test(name))return {scope:'Auxiliary',ordinal:null};
  return {scope:'Global',ordinal:null};
}
function roleOf(t:TensorRecord,t5Named:boolean):StoredRole {
  const n=t.name, r=t.role;
  if(r==='quant_scale'||/\.(?:weight_scale(?:_inv|_2)?|input_scale|scale_inv|zero_point|qzeros)$/i.test(n))return 'Scale';
  // Explicit T5-family source name grammar. Separate encoder/decoder/cross-attention.
  if(/^(?:encoder|decoder)\.block\.\d+\.layer\.\d+\.(?:SelfAttention|EncDecAttention)\.(?:q|k|v|o|relative_attention_bias)\.weight$/i.test(n))return 'Attention';
  if(/^(?:encoder|decoder)\.block\.\d+\.layer\.\d+\.DenseReluDense\.(?:wi|wi_0|wi_1|wo)\.weight$/i.test(n))return 'Feedforward';
  if(/^(?:encoder|decoder)\.(?:block\.\d+\.layer\.\d+\.layer_norm|final_layer_norm)\.weight$/i.test(n))return 'Norm';
  if(/^(?:encoder|decoder)\.block\.\d+\.layer\.\d+\.mlp\.router\.classifier\.(?:weight|bias)$/i.test(n))return 'Router';
  // Named vision projections are a storage role in their separate scope, never a language layer.
  if(/^(?:model\.)?(?:vision|visual|vision_tower|vision_model)\.(?:encoder\.)?(?:block|blocks|layers)\.\d+\.(?:attn|attention)\.(?:q_proj|k_proj|v_proj|o_proj|qkv|qkv_proj|proj)\.(?:weight|bias)$/i.test(n))return 'Attention';
  // Explicit GPT-NeoX publisher names: fused QKV, feedforward projections and named norms.
  if(/^gpt_neox\.layers\.\d+\.attention\.(?:query_key_value|dense)\.(?:weight|bias)$/i.test(n))return 'Attention';
  if(/^gpt_neox\.layers\.\d+\.mlp\.(?:dense_h_to_4h|dense_4h_to_h)\.(?:weight|bias)$/i.test(n))return 'Feedforward';
  if(/^gpt_neox\.(?:layers\.\d+\.(?:input_layernorm|post_attention_layernorm)|final_layer_norm)\.(?:weight|bias)$/i.test(n))return 'Norm';
  if(/^embed_out\.weight$/i.test(n)||/^(?:lm_head|output)\.weight$/i.test(n)||r==='output')return 'Output';
  if(/^gpt_neox\.embed_in\.weight$/i.test(n)||(t5Named&&n==='shared.weight')||r==='embedding')return 'Embedding';
  if(['attn_norm','ffn_norm','attn_q_norm','attn_k_norm','output_norm'].includes(r))return 'Norm';
  if(/\.mlp\.shared_expert_gate\.weight$/i.test(n))return 'Shared gate';
  if(/\.mlp\.shared_expert\.(?:gate_proj|up_proj|down_proj)\.weight$/i.test(n))return 'Shared expert projection';
  if(/^model\.language_model\.layers\.\d+\.mlp\.gate\.weight$/i.test(n))return 'Router';
  if(r==='ffn_router'||/\.(?:router|gate_kernel)\.(?:weight|bias)$/i.test(n))return 'Router';
  if(/^model\.layers\.\d+\.block_sparse_moe\.(?:input_linear|output_linear)\.weight$/i.test(n))return 'Expert';
  if(/^model\.language_model\.layers\.\d+\.mlp\.experts\.(?:gate_up_proj|down_proj)$/i.test(n))return 'Expert';
  if(/(?:\.experts\.\d+\.|ffn_(?:gate|up|down)(?:_up)?_exps\.)/i.test(n)&&/\.(?:weight|bias)$/i.test(n))return 'Expert';
  if(['attn_q','attn_k','attn_v','attn_qkv','attn_output'].includes(r))return 'Attention';
  if(['ffn_gate','ffn_up','ffn_down'].includes(r))return 'Feedforward';
  return 'Other';
}

export function storedAtlasIdentities(tensors:TensorRecord[]):StoredAtlasIdentity[] {
  const t5Named=tensors.some(t=>/^(?:encoder|decoder)\.block\.\d+\.layer\.\d+\.DenseReluDense\./i.test(t.name));
  return tensors.map(t=>{const {scope,ordinal,unknownPrefix}=storageScope(t.name);const scopeName=unknownPrefix?'Unknown: '+unknownPrefix:scope;return {name:t.name,scope,ordinal,role:roleOf(t,t5Named),groupKey:JSON.stringify([scope,unknownPrefix??null,ordinal]),groupLabel:ordinal===null?scopeName:scopeName+' '+ordinal};});
}
const SCOPE_ORDER:Record<StoredScope,number>={'Language layer':0,'Encoder block':1,'Decoder block':2,'Vision block':3,'Audio block':4,Auxiliary:5,'Unknown scope':6,Global:7};
export const STORED_ROLE_ORDER:StoredRole[]=['Embedding','Attention','Norm','Router','Expert','Shared expert projection','Shared gate','Feedforward','Scale','Output','Other'];
export const STORED_ROLE_CAPTIONS:Record<StoredRole,string>={Attention:'Attention storage',Feedforward:'FFN projections',Norm:'Normalization',Embedding:'Embedding storage',Output:'Output storage',Router:'Router storage',Expert:'Expert projections','Shared expert projection':'Shared expert projections','Shared gate':'Shared gate storage',Scale:'Scale sidecars',Other:'Unclassified storage'};

export function buildStoredAtlasGraph(tensors:TensorRecord[]):{nodes:GraphNode[];edges:GraphEdge[];evidence:'stored-name-scope'} {
  const identities=storedAtlasIdentities(tensors);
  const groups=new Map<string,{scope:StoredScope;ordinal:number|null;role:StoredRole;label:string;group:string;tensorNames:string[];paramCount:number;storedBytes:number}>();
  tensors.forEach((t,i)=>{
    const id=identities[i],unknownPrefix=storageScope(t.name).unknownPrefix;
    const scopeName=unknownPrefix?'Unknown: '+unknownPrefix:id.scope;
    const group=id.ordinal===null?scopeName:scopeName+' '+id.ordinal;
    const key=JSON.stringify([id.scope,unknownPrefix??null,id.ordinal,id.role]);
    const found=groups.get(key);
    if(found){found.tensorNames.push(t.name);found.paramCount+=t.elementCount;found.storedBytes+=t.byteLength;}else{
      groups.set(key,{scope:id.scope,ordinal:id.ordinal,role:id.role,label:group+' · '+STORED_ROLE_CAPTIONS[id.role],group,tensorNames:[t.name],paramCount:t.elementCount,storedBytes:t.byteLength});
    }
  });
  const ordered=[...groups.entries()].sort((a,b)=>SCOPE_ORDER[a[1].scope]-SCOPE_ORDER[b[1].scope]||(a[1].ordinal??Number.MAX_SAFE_INTEGER)-(b[1].ordinal??Number.MAX_SAFE_INTEGER)||STORED_ROLE_ORDER.indexOf(a[1].role)-STORED_ROLE_ORDER.indexOf(b[1].role)||a[0].localeCompare(b[0]));
  const nodes=ordered.map(([key,g],idx):GraphNode=>({id:key,label:g.label,opType:STORED_ROLE_CAPTIONS[g.role],group:g.group,layerIndex:g.ordinal,storageScope:g.scope,storageRole:g.role,storedBytes:g.storedBytes,tensorNames:g.tensorNames,paramCount:g.paramCount,x:100+idx%2*320,y:60+Math.floor(idx/2)*116}));
  // Tensor containers describe arrays, not an execution DAG. Parsed ONNX is a separate path.
  return {nodes,edges:[],evidence:'stored-name-scope'};
}

/** Shared physical row identity. Each cell retains every exact stored descriptor, not a last-writer-wins index. */
export interface PhysicalStorageGroup {
  key:string; scope:StoredScope; ordinal:number|null; label:string; members:TensorRecord[]; byRole:Map<StoredRole,TensorRecord[]>;
}
export function physicalStorageGroups(tensors:TensorRecord[]):PhysicalStorageGroup[]{
  const ids=storedAtlasIdentities(tensors);const groups=new Map<string,PhysicalStorageGroup>();
  tensors.forEach((t,i)=>{const id=ids[i];let g=groups.get(id.groupKey);if(!g){g={key:id.groupKey,scope:id.scope,ordinal:id.ordinal,label:id.groupLabel,members:[],byRole:new Map()};groups.set(id.groupKey,g);}g.members.push(t);const role=g.byRole.get(id.role)??[];role.push(t);g.byRole.set(id.role,role);});
  return [...groups.values()].sort((a,b)=>SCOPE_ORDER[a.scope]-SCOPE_ORDER[b.scope]||(a.ordinal??Number.MAX_SAFE_INTEGER)-(b.ordinal??Number.MAX_SAFE_INTEGER)||a.key.localeCompare(b.key));
}
export function shortPhysicalGroupLabel(group:PhysicalStorageGroup):string{
  const prefix:Record<StoredScope,string>={'Language layer':'L','Encoder block':'Enc','Decoder block':'Dec','Vision block':'Vis','Audio block':'Aud','Auxiliary':'Aux','Unknown scope':'?','Global':'Global'};
  return prefix[group.scope]+(group.ordinal===null?'':group.ordinal);
}
