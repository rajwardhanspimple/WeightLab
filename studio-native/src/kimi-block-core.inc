// Pinned transport slice only; this is not a whole-shard digest or model loading contract.
namespace {
constexpr U64 KimiBegin=1268562960,KimiEnd=1286110224;
constexpr auto KimiRegionID="627e8079e3ac133a93d922cae5813378a3c8b74dcf984efb3cfc22196453f684";
}
KimiRegion readKimiRegion(const CatalogData&cat,const KimiMetadata&meta,const QString&file,const Progress&pg){
    const auto pre=kimiExpertPreflight(cat,meta,1,0);
    require(pre["knownExpertStorageBytes"].toString()==QString::number(KimiEnd-KimiBegin),"Pinned Kimi L1/E0 descriptor coverage does not match the materialized region");
    QFile f(file);require(f.open(QIODevice::ReadOnly)&&U64(f.size())==KimiEnd-KimiBegin,"Choose the 17,547,264-byte contiguous L1/E0 capture, not the full shard or another expert");
    QByteArray captured;captured.reserve(KimiEnd-KimiBegin);while(!f.atEnd()){report(pg,"Checking local Kimi range",captured.size(),KimiEnd-KimiBegin);auto bytes=f.read(MiB);require(!bytes.isEmpty()&&U64(captured.size()+bytes.size())<=KimiEnd-KimiBegin,"Pinned range changed while reading");captured+=bytes;}
    KimiRegion out;out.sourceDigest=digest(captured);require(out.sourceDigest==KimiRegionID,"Kimi slice does not match the independently recorded publisher byte range");out.indexDigest=cat.indexHash;out.headerDigest=meta.headerSHA;out.configDigest=meta.configSHA;
    U64 cursor=KimiBegin;const auto evidence=pre["roles"].toArray();for(int k=0;k<3;k++){KimiStoredMatrix m;m.name=QString("w%1").arg(k+1);m.rows=k==1?3584:3072;m.cols=k==1?3072:3584;
        for(int scale:{0,1}){const auto fullName="language_model.model.layers.1.block_sparse_moe.experts.0."+m.name+(scale?".weight_scale":".weight_packed");QJsonObject rec;
            for(auto r:evidence)if(r.toObject()["tensor"]==fullName)rec=r.toObject();
            require(rec["dtype"]=="U8"&&rec["expertLocal"]==true&&rec["storedShape"].toArray()==QJsonArray{m.rows,m.cols/(scale?32:2)},"Source packed/scale dimensions disagree with declared storage");
            const U64 start=rec["absoluteStart"].toString().toULongLong(),end=rec["absoluteEndExclusive"].toString().toULongLong();require(start==cursor&&end>start&&end<=KimiEnd&&end-start==U64(m.rows*(m.cols/(scale?32:2))),"Noncontiguous Kimi region or invalid plane length");
            const auto bytes=captured.mid(int(start-KimiBegin),int(end-start));if(scale){m.scaleStart=start;m.scales=bytes;m.scaleHash=digest(bytes);}else{m.packedStart=start;m.packed=bytes;m.packedHash=digest(bytes);}cursor=end;
        }out.matrix<<m;
    }require(cursor==KimiEnd,"Incomplete Kimi source range");report(pg,"Verified all six Kimi planes",KimiEnd-KimiBegin,KimiEnd-KimiBegin);return out;
}
QJsonObject kimiStorageBlock(const KimiRegion&r,int role,int row,int group){
    require(role>=0&&role<r.matrix.size(),"Select w1, w2 or w3");const auto&m=r.matrix[role];require(row>=0&&row<m.rows&&group>=0&&group<m.cols/32&&m.packed.size()==m.rows*m.cols/2&&m.scales.size()==m.rows*m.cols/32,"Block is outside physical row/group");
    const int off=row*(m.cols/2)+group*16,si=row*(m.cols/32)+group,exp=uchar(m.scales[si]);static constexpr double mag[]={0,.5,1,1.5,2,3,4,6};QJsonArray values;const bool finite=exp!=255;const double factor=finite?std::ldexp(1.,exp-127):0;
    for(int c=0;c<32;c++){int byte=uchar(m.packed[off+c/2]),code=(byte>>(4*(c%2)))&15;double q=(code&8?-1.:1.)*mag[code&7];values<<QJsonObject{{"column",group*32+c},{"packedSourceByte",QString::number(m.packedStart+off+c/2)},{"nibble",c%2?"high":"low"},{"rawCode",code},{"signedZero",code==8},{"element",q},{"scaledValue",finite?QJsonValue(q*factor):QJsonValue(QJsonValue::Null)}};}
    return {{"schema","weightlab.kimi-mxfp4-storage-block/1"},{"sourceRevision",r.sourceDigest.startsWith("SYNTHETIC")?QJsonValue(QJsonValue::Null):QJsonValue("80aff651e9b2d2f5b9f70f92a0a7a77054418e16")},{"sourceShard","model-00002-of-000096.safetensors"},{"indexSHA256",r.indexDigest},{"configSHA256",r.configDigest},{"rawHeaderSHA256",r.headerDigest},{"regionSHA256",r.sourceDigest},{"regionBegin",QString::number(KimiBegin)},{"regionEndExclusive",QString::number(KimiEnd)},{"wholeShardVerified",false},{"checkpointVerified",false},{"layer",1},{"slot",0},{"matrix",m.name},{"logicalShape",QJsonArray{m.rows,m.cols}},{"storedPackedShape",QJsonArray{m.rows,m.cols/2}},{"storedScaleShape",QJsonArray{m.rows,m.cols/32}},{"packedPlaneSHA256",m.packedHash},{"scalePlaneSHA256",m.scaleHash},{"row",row},{"group",group},{"columns",QJsonArray{group*32,group*32+32}},{"packedBegin",QString::number(m.packedStart+off)},{"packedEndExclusive",QString::number(m.packedStart+off+16)},{"rawPackedHex",QString::fromLatin1(m.packed.mid(off,16).toHex())},{"scaleByteOffset",QString::number(m.scaleStart+si)},{"rawE8M0",exp},{"scale",finite?QJsonValue(factor):QJsonValue(QJsonValue::Null)},{"scaleAvailable",finite},{"values",values},{"canStage",false},{"inference",false},{"scope","One pinned source expert's raw group32 MXFP4 storage. No external hidden-basis correspondence, full Kimi operator, model quality or token routing is measured."}};
}
QJsonObject kimiStorageMap(const KimiStoredMatrix&m,const Progress&pg){
    require(m.rows>=8&&m.cols>=512&&m.cols%32==0&&m.packed.size()==m.rows*m.cols/2&&m.scales.size()==m.rows*m.cols/32,"Invalid physical matrix for overview");const int ng=m.cols/32;QJsonArray cells,codes,scales;QVector<U64> hist(16),exponents(256);const int twiceMag[8]={0,1,2,3,4,6,8,12};U64 finiteWords=0,missingWords=0;
    for(int br=0;br<8;br++)for(int bc=0;bc<16;bc++){
        const int r0=br*m.rows/8,r1=(br+1)*m.rows/8,g0=bc*ng/16,g1=(bc+1)*ng/16;double sum=0;U64 n=0,bad=0;
        for(int row=r0;row<r1;row++){if(!(row&127))report(pg,"Summarizing materialized "+m.name,row,m.rows);for(int g=g0;g<g1;g++){int exp=uchar(m.scales[row*ng+g]);exponents[exp]++;int acc=0;for(int j=0;j<16;j++){int byte=uchar(m.packed[(row*ng+g)*16+j]),a=byte&15,b=byte>>4;hist[a]++;hist[b]++;acc+=twiceMag[a&7]+twiceMag[b&7];}if(exp==255)bad+=32;else{n+=32;sum+=std::ldexp(double(acc),exp-128);}}}
        finiteWords+=n;missingWords+=bad;cells<<QJsonObject{{"rowBegin",r0},{"rowEndExclusive",r1},{"groupBegin",g0},{"groupEndExclusive",g1},{"finiteWords",double(n)},{"unavailableWords",double(bad)},{"meanAbs",n?QJsonValue(sum/double(n)):QJsonValue(QJsonValue::Null)}};
    }for(auto x:hist)codes<<double(x);for(auto n:exponents)scales<<double(n);
    return {{"matrix",m.name},{"rows",m.rows},{"columns",m.cols},{"groupsPerRow",ng},{"finiteWords",double(finiteWords)},{"unavailableWords",double(missingWords)},{"nibbleHistogram",codes},{"e8m0Histogram",scales},{"tileGrid",QJsonArray{8,16}},{"tiles",cells},{"scope","Mean absolute decoded stored coefficient in each physical matrix tile; no activation or traffic."}};
}
