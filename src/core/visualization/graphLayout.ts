import type { GraphNode, GraphEdge } from '../types';

export interface NodePosition {
  node: GraphNode; x: number; y: number; w: number; h: number; rank: number;
}
export interface EdgePosition {
  id: string; edge: GraphEdge; source: NodePosition; target: NodePosition;
  path: string; labelX: number; labelY: number;
}
export interface GraphLayout {
  nodes: NodePosition[]; edges: EdgePosition[]; headings: {label:string;x:number;y:number}[];
  width:number; height:number;
}
const W=248,H=70,COL=286,ROW=98,X=36,Y=62;
export function layoutGraph(nodes:GraphNode[],edges:GraphEdge[],declared:boolean):GraphLayout {
  const positions:NodePosition[]=[];
  const headings:GraphLayout['headings']=[];
  if(declared) {
    const byId=new Map(nodes.map(n=>[n.id,n]));
    const incoming=new Map(nodes.map(n=>[n.id,0]));
    const outgoing=new Map<string,string[]>();
    const ranks=new Map(nodes.map(n=>[n.id,0]));
    for(const edge of edges){
      if(!byId.has(edge.from)||!byId.has(edge.to))continue;
      incoming.set(edge.to,(incoming.get(edge.to)??0)+1);
      const list=outgoing.get(edge.from)??[];list.push(edge.to);outgoing.set(edge.from,list);
    }
    const queue=nodes.filter(n=>incoming.get(n.id)===0).map(n=>n.id);
    let cursor=0;const processed=new Set<string>();
    while(cursor<queue.length){
      const id=queue[cursor++];processed.add(id);
      for(const v of outgoing.get(id)??[]){
        ranks.set(v,Math.max(ranks.get(v)??0,(ranks.get(id)??0)+1));
        incoming.set(v,(incoming.get(v)??0)-1);
        if(incoming.get(v)===0)queue.push(v);
      }
    }
    // Malformed cyclic graph: keep actual declared edges, but lay unresolved nodes apart.
    let last=0;for(const rank of ranks.values())last=Math.max(last,rank);
    for(const n of nodes)if(!processed.has(n.id))ranks.set(n.id,++last);
    const rows=new Map<number,GraphNode[]>();
    for(const n of nodes){const rank=ranks.get(n.id)??0;const list=rows.get(rank)??[];list.push(n);rows.set(rank,list);}
    let maxCols=1;for(const row of rows.values())maxCols=Math.max(maxCols,row.length);
    for(const [rank,row] of [...rows.entries()].sort((a,b)=>a[0]-b[0])){
      const start=X+(maxCols-row.length)*COL/2;
      row.forEach((node,i)=>positions.push({node,x:start+i*COL,y:Y+rank*128,w:W,h:H,rank}));
      headings.push({label:'Declared rank '+rank,x:X,y:Y+rank*128-12});
    }
  } else {
    // Independent physical scopes occupy separate banks, sorted membership is not execution.
    const columns=new Map<string,GraphNode[]>();
    for(const node of nodes){const scope=node.storageScope??'Unclassified scope';const list=columns.get(scope)??[];list.push(node);columns.set(scope,list);}
    const physicalBanks=[...columns.values()].filter(list=>list.some(n=>n.layerIndex!==null)).length;
    let bankX=X;
    for(const [scope,list] of columns){
      const physical=list.some(n=>n.layerIndex!==null),shelf=physical?(physicalBanks===1?3:2):1;
      headings.push({label:scope,x:bankX,y:Y-15});
      const levels=new Map<string,GraphNode[]>();
      for(const node of list){const members=levels.get(node.group)??[];members.push(node);levels.set(node.group,members);}
      let row=0,maxUsed=1;
      for(const members of levels.values()){
        maxUsed=Math.max(maxUsed,Math.min(shelf,members.length));
        members.forEach((node,i)=>positions.push({node,x:bankX+(i%shelf)*COL,y:Y+(row+Math.floor(i/shelf))*ROW,w:W,h:H,rank:row+Math.floor(i/shelf)}));
        row+=Math.ceil(members.length/shelf);
      }
      bankX+=maxUsed*COL+18; // physical-bank boundaries remain disjoint
    }
  }
  const maxX=positions.reduce((m,n)=>Math.max(m,n.x+n.w),300);
  const maxY=positions.reduce((m,n)=>Math.max(m,n.y+n.h),200);
  const placed=new Map(positions.map(n=>[n.node.id,n]));
  let lane=0;const routed:EdgePosition[]=[];
  if(declared)edges.forEach((edge,i)=>{
    const source=placed.get(edge.from),target=placed.get(edge.to);if(!source||!target)return;
    const x1=source.x+source.w/2,y1=source.y+source.h,x2=target.x+target.w/2,y2=target.y;
    let path:string,labelX:number,labelY:number;
    if(target.rank-source.rank===1){
      const mid=(y1+y2)/2;path='M '+x1+' '+y1+' C '+x1+' '+mid+', '+x2+' '+mid+', '+x2+' '+y2;
      labelX=(x1+x2)/2;labelY=mid-4;
    }else{
      // Skip-rank / backwards edges bypass occupied node columns, no false intermediate node.
      const outside=maxX+28+lane++*16,outY=y1+12,inY=y2-12;
      path='M '+x1+' '+y1+' L '+x1+' '+outY+' L '+outside+' '+outY+' L '+outside+' '+inY+' L '+x2+' '+inY+' L '+x2+' '+y2;
      labelX=outside-6;labelY=(outY+inY)/2;
    }
    routed.push({id:JSON.stringify([edge.from,edge.to,edge.label??'',i]),edge,source,target,path,labelX,labelY});
  });
  return {nodes:positions,edges:routed,headings,width:maxX+48+lane*16,height:maxY+52};
}
