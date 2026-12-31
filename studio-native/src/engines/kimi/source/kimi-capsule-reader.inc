// Standalone operator-source format, not a model, conversion, or target binding.
// The v4 manifest is extensible by profile; this reader accepts ONLY the independently pinned Kimi range.
namespace {
struct KimiCapsulePart{QString name,role,matrix,kind;QVector<U64> shape,logical;U64 original=0,bytes=0;};
QVector<KimiCapsulePart> kimiCapsuleLayout(){
    QVector<KimiCapsulePart> out;U64 offset=KimiBegin;for(int k=0;k<3;++k){const QString name=QString("w%1").arg(k+1),role=k==0?"gate":k==1?"down":"up";const U64 row=k==1?3584:3072,col=k==1?3072:3584;
        for(int s=0;s<2;++s){const U64 n=row*(col/(s?32:2));out<<KimiCapsulePart{name+(s?".weight_scale":".weight_packed"),role,name,s?"scale":"packed",{row,col/(s?32:2)},{row,col},offset,n};offset+=n;}}
    require(offset==KimiEnd,"Internal pinned Kimi layout mismatch");return out;
}
QJsonObject kimiCapsuleManifest(const QStringList&hashes){
    const auto parts=kimiCapsuleLayout();require(parts.size()==hashes.size(),"Six Kimi planes required");QJsonArray chunks;
    for(int i=0;i<parts.size();++i){const auto&p=parts[i];hexHash(hashes[i]);QJsonArray shape,logical;for(auto v:p.shape)shape<<double(v);for(auto v:p.logical)logical<<double(v);chunks<<QJsonObject{{"name",p.name},{"matrix",p.matrix},{"semanticRole",p.role},{"kind",p.kind},{"dtype","U8"},{"storedShape",shape},{"logicalShape",logical},{"offset",double(p.original-KimiBegin)},{"length",double(p.bytes)},{"sourceBegin",QString::number(p.original)},{"sourceEndExclusive",QString::number(p.original+p.bytes)},{"sha256",hashes[i]}};}
    return {{"schema","weightlab.moex/4"},{"profile","kimi-k3.1-pinned-latent-mxfp4-situ/1"},{"source",QJsonObject{{"repository","moonshotai/Kimi-K3.1-Pro"},{"revision","80aff651e9b2d2f5b9f70f92a0a7a77054418e16"},{"shard","model-00002-of-000096.safetensors"},{"indexSHA256",kimiIndexPin()},{"configSHA256","d95037631e3f23bf527a9f476f25209b231b46853a84877b9c56d5672b8d1202"},{"rawHeaderSHA256","b91d17c110908e42f20e36949c0267fa43248364201a81a6db57dace3bf29776"},{"rangeSHA256",KimiRegionID},{"rangeBegin",QString::number(KimiBegin)},{"rangeEndExclusive",QString::number(KimiEnd)},{"wholeShardVerified",false},{"checkpointVerified",false},{"layer",1},{"slot",0}}},
        {"storage",QJsonObject{{"encoding","mxfp4"},{"element","E2M1"},{"scale","E8M0"},{"groupSize",32},{"packedOrder","low-nibble-first"},{"matrixOrder","output-major"},{"reservedScale",255}}},
        {"operator",QJsonObject{{"kind","situ-glu"},{"equation","W2((4*tanh((W1*x)/4)*sigmoid(W1*x))*(25*tanh((W3*x)/25)))"},{"sourceCommit","5e2296e447b9d076b231f87bc788b67ca693d271"},{"latentWidth",3584},{"intermediateWidth",3072},{"externalResidualWidth",7168},{"gateBeta",4.},{"upBeta",25.},{"adapterBytesIncluded",false},{"routerBytesIncluded",false}}},
        {"chunks",chunks},{"basisCorrespondence","unknown"},{"canStage",false},{"training",false}};
}
QByteArray kimiCapsulePrefix(const QByteArray&json){
    QByteArray p(64,0);std::memcpy(p.data(),"MOEX\x04",5);qToLittleEndian<quint32>(quint32(json.size()),reinterpret_cast<uchar*>(p.data()+8));std::memcpy(p.data()+12,rawHash(json).constData(),32);return p;
}
Model readKimiCapsuleModel(QFile&f,Model m,const Progress&pg){
    const U64 length=KimiEnd-KimiBegin;require(m.fileBytes>64+length&&m.fileBytes<=64+65536+length,"Pinned v4 capsule length outside declared range");
    auto p=exact(f,0,64);require(p.left(8)==QByteArray("MOEX\x04\0\0\0",8)&&std::all_of(p.cbegin()+44,p.cend(),[](char x){return !x;}),"Unsupported v4 capsule flags");
    const auto len=qFromLittleEndian<quint32>(reinterpret_cast<const uchar*>(p.constData()+8));require(len>0&&len<=65536&&m.fileBytes==64+len+length,"V4 manifest or payload length mismatch");
    auto raw=exact(f,64,len);require(digest(raw)==QString::fromLatin1(p.mid(12,32).toHex()),"V4 manifest checksum mismatch");const auto o=object(raw);const auto chunks=o["chunks"].toArray();require(chunks.size()==6,"Expected six v4 planes");
    QStringList hashes;for(auto v:chunks)hashes<<hexHash(v.toObject()["sha256"]);const auto declared=kimiCapsuleManifest(hashes);require(o==declared,"Unsupported v4 pinned source, operator or packed range contract");require(raw==QJsonDocument(declared).toJson(QJsonDocument::Compact),"V4 manifest must use canonical unique-key compact JSON");
    const auto layout=kimiCapsuleLayout();QCryptographicHash entire(QCryptographicHash::Sha256);m.headerBytes=64+len;
    for(int i=0;i<layout.size();++i){const auto&s=layout[i];const U64 off=m.headerBytes+s.original-KimiBegin;QCryptographicHash plane(QCryptographicHash::Sha256);
        for(U64 cursor=0;cursor<s.bytes;){report(pg,"Verifying v4 "+s.name,cursor,s.bytes);auto bytes=exact(f,off+cursor,qMin<U64>(MiB,s.bytes-cursor));plane.addData(bytes);entire.addData(bytes);cursor+=U64(bytes.size());}
        require(QString::fromLatin1(plane.result().toHex())==hashes[i],"V4 payload plane checksum mismatch");Tensor t;t.name=s.name;t.role=s.kind=="scale"?"Scale":"Expert";t.scope="Portable expert";t.roleEvidence="Pinned v4 physical MXFP4 "+s.kind+" plane; logical operator defined separately";t.layer=1;t.expert=0;t.dtype="U8";t.unitBytes=1;t.shape=s.shape;t.elements=s.bytes;t.bytes=s.bytes;t.offset=off;m.tensors<<t;
    }
    require(QString::fromLatin1(entire.result().toHex())==KimiRegionID,"V4 aggregate payload does not match pinned original source range");
    require(exact(f,0,64)==p&&exact(f,64,len)==raw,"V4 manifest changed during verification");
    m.format="MOEX v4";m.architecture="Pinned Kimi latent SiTU source";m.kimiLatentCapsule=true;m.archiveManifest=o;m.manifestHash=digest(raw);m.provenance="Original-range pin matched · six physical MXFP4 planes · no adapters, router, checkpoint binding or target staging";return m;
}
}
