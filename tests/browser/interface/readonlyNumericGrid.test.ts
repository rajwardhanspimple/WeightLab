import test from 'node:test';
import assert from 'node:assert/strict';
import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {NumericGrid} from '../../../src/components/inspection/NumericGrid';
import type {TensorRecord,WmapTileData} from '../../../src/core/types';

// Presentation fixtures only: no model file, source reader, serializer or mutation.
const tensor:TensorRecord={name:'read-only-declared-matrix',dtype:'F32',physicalShape:[2,2,2],logicalShape:[2,2,2],
  elementCount:8,byteOffset:0,relativeOffset:0,byteLength:32,layerIndex:0,role:'Other',group:'Layer 0',isRawOnly:false};
const values=Float32Array.from([1,2,3,4,0,NaN,Infinity]);
function render(t:TensorRecord,readOnlyFlag:boolean,outerIndex=1,selectedCell={row:0,col:1}){
  return renderToStaticMarkup(createElement(NumericGrid,{
    tensor:t,values,baseValues:values,outerIndex,selectedCell,blastRadiusCoords:[],isReadOnly:readOnlyFlag,
    onSelectCell:()=>assert.fail('SSR must not activate selection'),
    onCommitCellEdit:()=>assert.fail('SSR must not activate editing'),
  }));
}
const buttons=(markup:string)=>[...markup.matchAll(/<button\b[^>]*data-testid="readonly-grid-cell"[^>]*>/g)].map(m=>m[0]);
function label(button:string,expected:string){assert.ok(button.includes(`aria-label="${expected}`),button);}

test('read-only own displayed matrix cells expose native selection buttons, exact coordinates and distinct states',()=>{
  const markup=render(tensor,true);
  const cells=buttons(markup);
  assert.equal(cells.length,4);
  assert.ok(cells.every(c=>c.includes('type="button"')&&c.includes('data-outer="1"')));
  label(cells[0],'Read-only source outer 1, row 0, column 0; Value preview 0');
  label(cells[1],'Read-only source outer 1, row 0, column 1; Nonfinite preview NaN; read-only selection');
  label(cells[2],'Read-only source outer 1, row 1, column 0; Nonfinite preview +Infinity; read-only selection');
  label(cells[3],'Read-only source outer 1, row 1, column 1; Unavailable; read-only selection');
  assert.equal(cells.filter(c=>c.includes('aria-pressed="true"')).length,1);
  assert.ok(cells[1].includes('aria-pressed="true"')&&cells[1].includes('data-row="0" data-col="1"'));
  assert.ok(markup.includes('Read-only Matrix Inspector')&&markup.includes('3/4 own positions'));
  assert.ok(markup.includes('Selected outer 1, row 0, column 1'));
  assert.ok(!markup.includes('<input'));
});

test('derived WMAP exposes tile coordinates and aggregate-only labels even with a nonzero source outer selector',()=>{
  const tile:WmapTileData={rows:2,cols:2,absMax:Float32Array.from([100,200,300,400]),signedMean:Float32Array.from([50.5,101,151.5,202]),
    stdDev:Float32Array.from([49.5,99,148.5,198]),minVal:1,maxVal:400,
    patternScope:{kind:'complete-all-outer',outerCount:2,observedScalarCount:8,declaredScalarCount:8}};
  // The derived branch remains selection-only even when the parent read-only flag is false.
  const markup=render({...tensor,wmapTile:tile},false,7,{row:1,col:0}), cells=buttons(markup);
  assert.equal(cells.length,4);
  assert.ok(cells.every(c=>c.includes('type="button"')&&!c.includes('data-outer=')&&c.includes('derived aggregate, not a source scalar')));
  label(cells[0],'Derived WMAP tile row 0, column 0; Tile mean preview 50.5');
  label(cells[2],'Derived WMAP tile row 1, column 0; Tile mean preview 151.5');
  assert.ok(cells[2].includes('aria-pressed="true"'));
  assert.ok(markup.includes('Selected derived tile row 1, column 0')&&markup.includes('all 2 outer matrix slice(s)'));
  assert.ok(!markup.includes('<input'));
});

test('unavailable derived pattern remains unavailable rather than becoming a source scalar or zero',()=>{
  const tile:WmapTileData={rows:1,cols:2,absMax:Float32Array.from([0,0]),signedMean:Float32Array.from([0,0]),stdDev:Float32Array.from([0,0]),minVal:0,maxVal:0,
    patternScope:{kind:'unavailable'}};
  const markup=render({...tensor,wmapTile:tile},true), cells=buttons(markup);
  assert.equal(cells.length,2);
  assert.ok(cells.every(c=>c.includes('Unavailable')&&c.includes('not a source scalar')));
  assert.ok(markup.includes('No source pattern available'));
  assert.ok(!markup.includes('<input'));
});

test('writable matrix retains its original virtualized presentation and no new read-only selection controls',()=>{
  const markup=render(tensor,false);
  assert.ok(markup.includes('Virtualized Matrix Editor')&&markup.includes('3/4 own positions'));
  assert.equal(buttons(markup).length,0);
  assert.ok(!markup.includes('read-only selection')&&!markup.includes('Read-only Matrix Inspector')&&!markup.includes('Selected outer 1'));
});

test('read-only grid exposes ARIA grid roles, counts, 1-based indices, roving tabIndex and keyboard hint',()=>{
  const markup=render(tensor,true,1,{row:0,col:1});
  assert.match(markup,/role="grid"[^>]*aria-label="Read-only matrix inspector for read-only-declared-matrix, outer 1"/);
  assert.ok(markup.includes('aria-rowcount="3"')&&markup.includes('aria-colcount="3"')&&markup.includes('aria-readonly="true"'));
  assert.ok(markup.includes('role="row" aria-rowindex="1"'));
  assert.ok(markup.includes('role="row" aria-rowindex="2"')&&markup.includes('role="row" aria-rowindex="3"'));
  assert.ok(markup.includes('role="columnheader" aria-colindex="1"'));
  assert.ok(markup.includes('role="columnheader" aria-colindex="2"')&&markup.includes('role="columnheader" aria-colindex="3"'));
  assert.equal([...markup.matchAll(/role="rowheader" aria-colindex="1"/g)].length,2);
  const gridcells=[...markup.matchAll(/<div\b[^>]*role="gridcell"[^>]*>/g)].map(m=>m[0]);
  assert.equal(gridcells.length,4);
  assert.ok(gridcells[0].includes('aria-colindex="2"')&&gridcells[0].includes('aria-selected="false"'));
  assert.ok(gridcells[1].includes('aria-colindex="3"')&&gridcells[1].includes('aria-selected="true"'));
  assert.ok(gridcells[2].includes('aria-colindex="2"')&&gridcells[2].includes('aria-selected="false"'));
  assert.ok(gridcells[3].includes('aria-colindex="3"')&&gridcells[3].includes('aria-selected="false"'));
  const cells=buttons(markup);
  assert.equal(cells.filter(c=>c.includes('tabindex="0"')).length,1);
  assert.equal(cells.filter(c=>c.includes('tabindex="-1"')).length,3);
  assert.ok(cells[1].includes('tabindex="0"'));
  assert.ok(markup.includes('Arrow keys, Home/End, PageUp/PageDown navigate'));
});

test('writable grid exposes ARIA gridcell semantics, coordinate labels, roving tabIndex and focus-visible styling',()=>{
  const markup=render(tensor,false,1,{row:1,col:0});
  assert.match(markup,/role="grid"[^>]*aria-label="Matrix editor for read-only-declared-matrix, outer 1"/);
  assert.ok(markup.includes('aria-rowcount="3"')&&markup.includes('aria-colcount="3"')&&markup.includes('aria-readonly="false"'));
  const gridcells=[...markup.matchAll(/<div\b[^>]*role="gridcell"[^>]*>/g)].map(m=>m[0]);
  assert.equal(gridcells.length,4);
  assert.ok(gridcells[0].includes('aria-colindex="2"')&&gridcells[0].includes('aria-selected="false"')&&gridcells[0].includes('aria-readonly="false"'));
  assert.ok(gridcells[0].includes('aria-label="Outer 1, row 0, column 0; Value 0.0000"'));
  assert.ok(gridcells[2].includes('aria-colindex="2"')&&gridcells[2].includes('aria-selected="true"')&&gridcells[2].includes('tabindex="0"'));
  assert.ok(gridcells[3].includes('aria-readonly="true"')&&gridcells[3].includes('aria-label="Outer 1, row 1, column 1; Unavailable"'));
  assert.equal(gridcells.filter(c=>c.includes('tabindex="0"')).length,1);
  assert.equal(gridcells.filter(c=>c.includes('tabindex="-1"')).length,3);
  assert.ok(gridcells.every(c=>c.includes('focus-visible:outline-2')&&c.includes('focus-visible:outline-text-bright')));
});

test('roving tabIndex falls back to the first visible cell when selectedCell is out of range',()=>{
  const writableMarkup=render(tensor,false,1,{row:99,col:99});
  const writableCells=[...writableMarkup.matchAll(/<div\b[^>]*role="gridcell"[^>]*>/g)].map(m=>m[0]);
  assert.equal(writableCells.filter(c=>c.includes('tabindex="0"')).length,1);
  assert.ok(writableCells[0].includes('data-row="0" data-col="0" tabindex="0"'));

  const readonlyMarkup=render(tensor,true,1,{row:99,col:99});
  const readonlyCells=buttons(readonlyMarkup);
  assert.equal(readonlyCells.filter(c=>c.includes('tabindex="0"')).length,1);
  assert.ok(readonlyCells[0].includes('data-row="0" data-col="0"')&&readonlyCells[0].includes('tabindex="0"'));
});
