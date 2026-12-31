import {getMatrixDims,TensorRecord,WmapTileData} from '../types';
export function matrixEvidence(t:TensorRecord,values:Float32Array,base:Float32Array,outer:number){
  const derived=t.wmapTile;
  const d=getMatrixDims(t.logicalShape);
  const rows=derived?.rows??d.rows,cols=derived?.cols??d.cols;
  const offset=derived?0:outer*rows*cols;
  const data=derived?.patternScope?.kind==="unavailable"?new Float32Array(0):derived?.signedMean??values;
  const baseline=derived?new Float32Array(0):base;
  const available=Math.max(0,Math.min(rows*cols,data.length-offset));
  return {rows,cols,outerCount:derived?1:d.outerDims.reduce((a,b)=>a*b,1),derived:!!derived,data,baseline,offset,available,declared:rows*cols};
}
export function valueAt(v:Float32Array,i:number):number|undefined{return Number.isSafeInteger(i)&&i>=0&&i<v.length?v[i]:undefined}
export function matrixEvidenceText(v:number|undefined,format:(n:number)=>string):string{return v===undefined?"Unavailable":Number.isNaN(v)?"NaN":v===Infinity?"+Infinity":v===-Infinity?"-Infinity":format(v)}
export function patternScopeLabel(t:WmapTileData):string{
  switch(t.patternScope?.kind){case "complete-all-outer":return "Declared full pattern · all "+t.patternScope.outerCount+" outer matrix slice(s)";case "sample-prefix":return "Recorded prefix sample · "+t.patternScope.observedScalarCount+" / "+t.patternScope.declaredScalarCount+" source positions";case "unavailable":return "No source pattern available";default:return "Legacy snapshot · coverage/outer scope unestablished"}
}
