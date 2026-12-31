import test from 'node:test';import assert from 'node:assert/strict';
import {parseSafetensors,serializeSafetensors} from '../../../src/core/formats/formatsCodec';
import {byteIndexForPhysicalCell,describeTensorByte,buildTensorEditor3DData} from '../../../src/core/visualization/tensorEditor3DLayout';
const bytes=new Uint8Array(new Float32Array([1,2,3,4,100,200,300,400]).buffer);
test('rank3 exact selected cell, outer and individual byte survive byte join; unavailable never clamps',()=>{
 const m=parseSafetensors(serializeSafetensors([],[{name:'rank3',dtype:'F32',logicalShape:[2,2,2],rawBytes:bytes}]),'rank3.safetensors'),t=m.tensors[0];
 const i=byteIndexForPhysicalCell(t,'F32',0,0,1,bytes.length);assert.equal(i,16);
 for(let b=0;b<4;b++){const d=describeTensorByte(t,'F32',bytes,undefined,new Float32Array([999]),i!+b);assert.equal(d.outerIndex,1);assert.equal(d.row,0);assert.equal(d.col,0);assert.equal(d.byteIndex,16+b);assert.equal(d.decodedFloat,100);assert.equal(d.fileOffset,t.byteOffset+16+b);}
 assert.equal(byteIndexForPhysicalCell(t,'F32',0,0,1,16),null);assert.throws(()=>describeTensorByte(t,'F32',bytes.slice(0,16),undefined,new Float32Array(),16),/unavailable/);
 const scene=buildTensorEditor3DData({tensor:t,dtype:'F32',rawBytes:bytes.slice(0,16),baseRawBytes:bytes,floats:new Float32Array(),selectedByteIndex:16,selectedBitIndex:0,viewMode:'all-binary-hex'});assert.equal(scene.selectedByteBox,null);assert.equal(scene.selectedBitBox,null);
 const copy=Uint8Array.from(bytes);copy[i!]^=0x80;assert.equal(copy[0],bytes[0]);assert.notEqual(copy[16],bytes[16]);assert.equal(copy.filter((v,j)=>v!==bytes[j]).length,1);
});
test('Q4_0 shared nibble byte mapping and incomplete physical block do not masquerade as a unique exact float',()=>{
 let raw=new Uint8Array(36);raw[1]=0x3c;raw[19]=0x3c;raw[2]=0xf1;raw[20]=0xe2;
 const t={name:'q4',dtype:'Q4_0',logicalShape:[2,1,32],physicalShape:[2,1,32],elementCount:64,byteOffset:123,byteLength:36,relativeOffset:0,layerIndex:0,role:'other',group:'q4',isRawOnly:false};
 assert.equal(byteIndexForPhysicalCell(t,'Q4_0',0,0,1,36),20);assert.equal(byteIndexForPhysicalCell(t,'Q4_0',0,16,1,36),20);
 const d=describeTensorByte(t,'Q4_0',raw,undefined,new Float32Array(),20);assert.equal(d.outerIndex,1);assert.equal(d.col,0);assert.equal(d.representativeSharedBlock,true);assert.equal(d.fileOffset,143);assert.equal(d.decodedFloat,-6);
 assert.equal(byteIndexForPhysicalCell(t,'Q4_0',0,0,1,19),null);const tail=describeTensorByte(t,'Q4_0',raw.slice(0,19),undefined,new Float32Array(),18);assert.equal(tail.decodedAvailable,false);
});

test('Wide selected F64 and integer labels derive from exact complete raw words, not infinity/rounded Float32 preview',async()=>{
 const {exactWideScalarLabel}=await import('../../../src/core/formats/quantCodecs');const f=new Uint8Array(8);new DataView(f.buffer).setFloat64(0,1e100,true);assert.deepEqual(exactWideScalarLabel('F64',f),{label:'1e+100',finite:true,numeric:1e100});assert.equal(exactWideScalarLabel('F64',f.subarray(0,4)),null);
 const i=new Uint8Array(8);new DataView(i.buffer).setBigInt64(0,9007199254740993n,true);assert.equal(exactWideScalarLabel('I64',i)?.label,'9007199254740993');
});
