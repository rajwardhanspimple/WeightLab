import type {ByteMapSegment,ModelFormat} from '../../core/types';

/** Presentation-only vocabulary for the existing segment map. No address or layout calculation. */
export interface ByteMapPresentation {
  kind:'file'|'shards'|'catalog'|'fixture'|'snapshot'|'archive'|'declared';
  heading:string;
  detail:string;
  offsetLabel:string;
  lengthLabel:string;
  sizeLabel:string;
}

export function byteMapPresentation(format:ModelFormat,formatVersion:string,sourceFileCount:number,syntheticFixture:boolean):ByteMapPresentation{
  if(syntheticFixture)return {
    kind:'fixture',heading:'Virtual fixture segment map',detail:'Generated fixture layout; no original file coordinates or downloaded bytes.',
    offsetLabel:'Virtual fixture offset',lengthLabel:'Virtual segment extent',sizeLabel:'Reported virtual size',
  };
  if(format==='safetensors'&&formatVersion==='SafeTensors · Live HF')return {
    kind:'catalog',heading:'Catalog segment map',detail:'Virtual tensor order; sizes can be provisional or placeholders, not shard-file offsets or resident bytes.',
    offsetLabel:'Virtual catalog offset',lengthLabel:'Catalog segment extent',sizeLabel:'Reported catalog size',
  };
  if(format==='safetensors'&&Number.isSafeInteger(sourceFileCount)&&sourceFileCount>1&&formatVersion===`SafeTensors v1 (${sourceFileCount} shards)`)return {
    kind:'shards',heading:'Sharded segment map',detail:'Virtual concatenation of separate shard files; not a single physical file address space.',
    offsetLabel:'Virtual concatenated shard offset',lengthLabel:'Declared segment extent',sizeLabel:'Combined file sizes',
  };
  if((sourceFileCount===0||sourceFileCount===1)&&((format==='gguf'&&/^GGUF v[23]$/.test(formatVersion))||
    (format==='safetensors'&&(formatVersion==='SafeTensors v1'||(sourceFileCount===1&&formatVersion==='SafeTensors v1 (1 shards)')))))return {
    kind:'file',heading:'File segment map',detail:'Declared positions within the opened file; this map does not establish contiguous coverage or resident payload.',
    offsetLabel:'Declared file offset',lengthLabel:'Declared segment extent',sizeLabel:'Reported file size',
  };
  if((sourceFileCount===0||sourceFileCount===1)&&format==='wmap'&&/^WMAP v[12](?: · MoE Patches)?$/.test(formatVersion))return {
    kind:'snapshot',heading:'Snapshot segment map',detail:'Coordinates in the WMAP snapshot file, not original model tensor bytes.',
    offsetLabel:'Snapshot-file offset',lengthLabel:'Snapshot segment extent',sizeLabel:'Reported snapshot size',
  };
  if((sourceFileCount===0||sourceFileCount===1)&&format==='moex'&&/^MOEX v1 \(.+\)$/.test(formatVersion))return {
    kind:'archive',heading:'Archive segment map',detail:'Coordinates in the MOEX archive file, not authenticated original-source positions.',
    offsetLabel:'Archive-file offset',lengthLabel:'Archive segment extent',sizeLabel:'Reported archive size',
  };
  return {
    kind:'declared',heading:'Declared segment map',detail:'Coordinate origin and full coverage are not established by this view.',
    offsetLabel:'Declared map offset',lengthLabel:'Declared segment extent',sizeLabel:'Reported size',
  };
}

const exactNonnegative=(n:number)=>Number.isSafeInteger(n)&&n>=0;
const displayedSize=(n:number)=>exactNonnegative(n)?`${n.toLocaleString('en-US')} B`:'Unavailable exact size';
const displayedOffset=(n:number)=>exactNonnegative(n)?`0x${n.toString(16).toUpperCase()}`:'Unavailable exact offset';

export function byteMapSegmentLabel(scope:ByteMapPresentation,seg:Pick<ByteMapSegment,'label'|'byteOffset'|'byteLength'>):string{
  return `${seg.label} · ${scope.offsetLabel} ${displayedOffset(seg.byteOffset)} · ${scope.lengthLabel} ${displayedSize(seg.byteLength)}`;
}

export function byteMapOverviewLabel(scope:ByteMapPresentation,count:number,reportedByteSize:number):string{
  return `${count.toLocaleString('en-US')} segments · ${scope.sizeLabel} ${displayedSize(reportedByteSize)}`;
}
