// MOEX v3 (declared projection/1) is a derived operator, not a source-bound candidate.
QString coordinateMapHash(int n,int stride,int offset);
constexpr auto DerivationProfile="stride2-prefix-swiglu/1";
QJsonObject derivedAxes(int h,int f,int p){
    return {{"hiddenStride",2},{"hiddenOffset",p},{"intermediateStart",0},{"intermediateCount",f},
        {"inputIndicesU32LESHA256",coordinateMapHash(h,2,p)},{"outputIndicesU32LESHA256",coordinateMapHash(h,2,p)},{"intermediateIndicesU32LESHA256",coordinateMapHash(f,1,0)}};
}
void validateParentRef(const QJsonObject&o){
    fields(o,{"archiveSHA256","manifestSHA256","hidden","intermediate","dtype","layer","slot"});
    hexHash(o["archiveSHA256"]);hexHash(o["manifestSHA256"]);integer(o["hidden"],1,4096,"parent hidden");integer(o["intermediate"],1,4096,"parent intermediate");
    require(QStringList{"BF16","F16","F32"}.contains(o["dtype"].toString()),"Unsupported parent float type");integer(o["layer"],0,65535,"parent layer");integer(o["slot"],0,65535,"parent slot");
}
Model readDerivedModel(QFile&f,Model m,const Progress&pg){
    require(m.fileBytes>=65&&m.fileBytes<=64*MiB,"Derived capsule outside bounded size");const auto prefix=exact(f,0,64);
    require(prefix.left(8)==QByteArray("MOEX\x03\0\0\0",8)&&std::all_of(prefix.cbegin()+44,prefix.cend(),[](char v){return !v;}),"Unsupported derived capsule version or flags");
    const auto n=qFromLittleEndian<quint32>(reinterpret_cast<const uchar*>(prefix.constData()+8));require(n>0&&n<=65536&&64+n<m.fileBytes,"Invalid derived manifest length");
    const auto raw=exact(f,64,n);const auto id=digest(raw);require(id==QString::fromLatin1(prefix.mid(12,32).toHex()),"Derived manifest digest mismatch");const auto o=object(raw);
    fields(o,{"schema","profile","source","receiver","map","chunks","basisCorrespondence","canStage","training","router"});
    require(o["schema"]=="weightlab.moex/3"&&o["profile"]==DerivationProfile&&o["basisCorrespondence"]=="unknown"&&o["router"]=="not included"&&o["training"]==QJsonValue(false)&&o["canStage"]==QJsonValue(false),"Unsupported derived operator contract");
    const auto s=o["source"].toObject(),r=o["receiver"].toObject();validateParentRef(s);validateParentRef(r);
    const int h=r["hidden"].toInt(),ff=r["intermediate"].toInt();const QString dtype=s["dtype"].toString();const int unit=safeType(dtype).unit;
    require(s["hidden"].toInt()==2*h&&s["intermediate"].toInt()==2*ff&&U64(h)*ff<=524288,"Wrong declared parent geometry");
    const auto map=o["map"].toObject();const int parity=int(integer(map["hiddenOffset"],0,1,"parity"));require(map==derivedAxes(h,ff,parity),"Derived map is not the declared stride and prefix");
    const QStringList roles{"gate.weight","up.weight","down.weight"};const auto chunks=o["chunks"].toArray();require(chunks.size()==3,"Derived operator must contain exactly three projections");
    const U64 part=U64(h)*ff*unit;U64 abs=64+n;m.headerBytes=abs;
    for(int i=0;i<3;i++){const auto c=chunks[i].toObject();fields(c,{"role","dtype","shape","offset","length","sha256"});
        const QVector<U64> dims{U64(i==2?h:ff),U64(i==2?ff:h)};require(c["role"]==roles[i]&&c["dtype"]==dtype&&shape(c["shape"])==dims&&integer(c["offset"],0,64*MiB,"offset")==U64(i)*part&&integer(c["length"],1,64*MiB,"length")==part,"Derived matrix layout disagrees with declared map");
        Spec spec{roles[i],dtype,dims,part,abs,{}, {}};require(hashSegment(f,abs,part,&spec,nullptr,pg,"Validating derived "+roles[i])==hexHash(c["sha256"]),"Derived matrix checksum mismatch");
        Tensor t;t.name=roles[i];t.dtype=dtype;t.shape=dims;t.elements=U64(h)*ff;t.unitBytes=unit;t.offset=abs;t.bytes=part;t.role="Expert";t.scope="Derived operator";t.roleEvidence="Declared coordinate-map output, not a checkpoint expert slot";m.tensors<<t;abs+=part;
    }
    require(abs==m.fileBytes,"Trailing or missing derived payload");m.derivedOperator=true;m.format="MOEX v3";m.architecture="Derived SwiGLU operator";m.archiveManifest=o;m.manifestHash=id;
    m.provenance="Payload verified · source/receiver lineage requires original-archive replay · no checkpoint slot, router or staging";return m;
}
constexpr auto AlignedExpertProfile="basis-aligned-swiglu/1";
Model readAlignedMoexModel(QFile&f,Model m,const Progress&pg){
    require(m.fileBytes>=65&&m.fileBytes<=MaxExactJson,"Aligned expert capsule outside bounded size");
    const auto prefix=exact(f,0,64);
    require(prefix.left(8)==QByteArray("MOEX\x07\0\0\0",8)&&std::all_of(prefix.cbegin()+44,prefix.cend(),[](char v){return !v;}),"Unsupported aligned capsule version or flags");
    const auto n=qFromLittleEndian<quint32>(reinterpret_cast<const uchar*>(prefix.constData()+8));
    require(n>0&&n<=65536&&64+U64(n)<m.fileBytes,"Invalid aligned manifest length");
    const auto raw=exact(f,64,n);
    const auto id=digest(raw);
    require(id==QString::fromLatin1(prefix.mid(12,32).toHex()),"Aligned manifest digest mismatch");
    const auto o=object(raw);
    fields(o,{"schema","profile","alignmentMode","basisCorrespondence","receiver","chunks","canStage","training","router","runtimeWrapperRequired"});
    const QString modeStr=o["alignmentMode"].toString();
    const QString basis=o["basisCorrespondence"].toString();
    const bool validModeBasisPair =
        (modeStr=="whitened_ridge" && (basis=="verified-whitened-ridge" || basis=="verified-tikhonov-ridge")) ||
        (modeStr=="weight_space_svd" && basis=="weight-space-only (uncalibrated basis rotation ambiguity)");
    require(o["schema"]=="weightlab.moex/7"&&o["profile"]==AlignedExpertProfile&&
            validModeBasisPair&&
            o["router"]=="not included"&&o["training"]==QJsonValue(false)&&o["canStage"]==QJsonValue(false)&&
            o["runtimeWrapperRequired"]==QJsonValue(false),
            "Unsupported aligned expert contract");
    const auto r=o["receiver"].toObject();
    fields(r,{"hidden","intermediate","dtype"});
    const int h=int(integer(r["hidden"],1,8192,"aligned hidden"));
    const int ff=int(integer(r["intermediate"],1,8192,"aligned intermediate"));
    const QString dtype=r["dtype"].toString();
    require(QStringList{"BF16","F16","F32"}.contains(dtype),"Unsupported aligned expert float type");
    const int unit=safeType(dtype).unit;
    const QStringList roles{"gate.weight","up.weight","down.weight"};
    const auto chunks=o["chunks"].toArray();
    require(chunks.size()==3,"Aligned expert must contain exactly three projections");
    const U64 part=U64(h)*U64(ff)*U64(unit);
    U64 abs=64+U64(n);
    m.headerBytes=abs;
    for(int i=0;i<3;i++){
        const auto c=chunks[i].toObject();
        fields(c,{"role","dtype","shape","offset","length","sha256"});
        const QVector<U64> dims{U64(i==2?h:ff),U64(i==2?ff:h)};
        require(c["role"]==roles[i]&&c["dtype"]==dtype&&shape(c["shape"])==dims&&
                integer(c["offset"],0,MaxExactJson,"offset")==U64(i)*part&&
                integer(c["length"],1,MaxExactJson,"length")==part,
                "Aligned matrix layout disagrees with declared receiver shape");
        Spec spec{roles[i],dtype,dims,part,abs,{},{}};
        require(hashSegment(f,abs,part,&spec,nullptr,pg,"Validating aligned "+roles[i])==hexHash(c["sha256"]),
                "Aligned matrix checksum mismatch");
        Tensor t;t.name=roles[i];t.dtype=dtype;t.shape=dims;t.elements=U64(h)*U64(ff);t.unitBytes=unit;t.offset=abs;t.bytes=part;
        t.role="Expert";t.scope="Aligned expert";t.roleEvidence="Offline basis-aligned SwiGLU expert, not a bound checkpoint slot";
        m.tensors<<t;abs+=part;
    }
    require(abs==m.fileBytes,"Trailing or missing aligned payload");
    m.alignedExpert=true;m.format="MOEX v7";m.architecture="Aligned SwiGLU expert";m.archiveManifest=o;m.manifestHash=id;
    m.provenance="Payload verified · basis-aligned SwiGLU expert · no checkpoint slot, router or staging";
    return m;
}
