// Derived exact external-coordinate wrapper. Its original packed source and gamma
// are pinned; derived adapter lineage is NOT authenticated merely by self hashes.
struct KimiWrapperPart{QString name,dtype,role,derivation;QVector<U64> dims;U64 bytes=0;};
QVector<KimiWrapperPart> kimiWrapperLayout(int h){
    require(h>0&&h<=3584,"Supported projected external width is 1..3584");QVector<KimiWrapperPart> parts;for(auto p:kimiCapsuleLayout())parts<<KimiWrapperPart{p.name,"U8",p.kind=="scale"?"Scale":"Expert","original-plane-byte-copy",p.shape,p.bytes};
    parts<<KimiWrapperPart{"shared_down_gather.weight","BF16","Auxiliary","original-down-column-gather",{3584,U64(h)},U64(3584)*h*2}
         <<KimiWrapperPart{"shared_post_mix_norm.weight","BF16","Norm","original-norm-byte-copy",{3584},7168}
         <<KimiWrapperPart{"shared_up_gather.weight","BF16","Auxiliary","original-up-row-gather",{U64(h),3584},U64(h)*3584*2};
    return parts;
}
QJsonObject kimiWrapperManifest(int h,bool spread,QString parentFile,QString parentManifest,const QStringList&hashes){
    hexHash(parentFile);hexHash(parentManifest);const auto layout=kimiWrapperLayout(h);require(hashes.size()==9,"Nine wrapper chunks required");
    QJsonArray parts;U64 off=0;for(int i=0;i<layout.size();++i){auto p=layout[i];hexHash(hashes[i]);QJsonArray dims;for(auto d:p.dims)dims<<double(d);parts<<QJsonObject{{"name",p.name},{"dtype",p.dtype},{"role",p.role},{"derivation",p.derivation},{"shape",dims},{"offset",double(off)},{"length",double(p.bytes)},{"sha256",hashes[i]}};off+=p.bytes;}
    return{{"schema","weightlab.moex/5"},{"profile","kimi-declared-external-residual-wrapper/1"},{"source",QJsonObject{{"v4FileSHA256",parentFile},{"v4ManifestSHA256",parentManifest},{"revision","80aff651e9b2d2f5b9f70f92a0a7a77054418e16"},{"indexSHA256",kimiIndexPin()},{"configSHA256","d95037631e3f23bf527a9f476f25209b231b46853a84877b9c56d5672b8d1202"},{"rawHeaderSHA256","b91d17c110908e42f20e36949c0267fa43248364201a81a6db57dace3bf29776"},{"expertRangeSHA256",KimiRegionID},{"adapterRangeSHA256",KimiAdapterSHA},{"wholeShardVerified",false},{"checkpointVerified",false},{"layer",1},{"slot",0}}},
        {"map",QJsonObject{{"kind",spread?"uniform-floor-spread":"prefix"},{"originalResidualWidth",7168},{"externalWidth",h},{"inputAndOutput",declaredMapReceipt(declaredCoordinates(7168,h,spread))}}},
        {"operator",QJsonObject{{"kind","unit-mix-residual-situ-wrapper"},{"latentWidth",3584},{"intermediateWidth",3072},{"gateBeta",4},{"upBeta",25},{"rmsNormEpsilon",1e-5},{"normDenominator",3584},{"unitMixingWeight",1},{"routerIncluded",false},{"operatorSourceCommit","5e2296e447b9d076b231f87bc788b67ca693d271"},{"derivedAdapterReplayRequired",true}}},
        {"chunks",parts},{"basisCorrespondence","unknown"},{"canStage",false},{"training",false}};
}
QByteArray kimiWrapperPrefix(const QByteArray&json){
    QByteArray p(64,0);std::memcpy(p.data(),"MOEX\x05",5);qToLittleEndian<quint32>(quint32(json.size()),reinterpret_cast<uchar*>(p.data()+8));std::memcpy(p.data()+12,rawHash(json).constData(),32);return p;
}
Model readKimiWrapperModel(QFile&f,Model m,const Progress&pg){
    require(m.fileBytes>64&&m.fileBytes<=80*MiB,"Projected wrapper outside bounded size");const auto prefix=exact(f,0,64);require(prefix.left(8)==QByteArray("MOEX\x05\0\0\0",8)&&std::all_of(prefix.cbegin()+44,prefix.cend(),[](char z){return !z;}),"Unsupported wrapper version/flags");
    const U64 n=qFromLittleEndian<quint32>(reinterpret_cast<const uchar*>(prefix.constData()+8));require(n>0&&n<=131072&&64+n<m.fileBytes,"Invalid projected wrapper manifest length");const auto raw=exact(f,64,n);require(digest(raw)==QString::fromLatin1(prefix.mid(12,32).toHex()),"Wrapper manifest digest mismatch");
    const auto o=object(raw),map=o["map"].toObject(),src=o["source"].toObject();const int h=int(integer(map["externalWidth"],1,3584,"wrapper external width"));const bool spread=map["kind"]=="uniform-floor-spread";require(spread||map["kind"]=="prefix","Unknown wrapper coordinate map");
    const auto chunks=o["chunks"].toArray();require(chunks.size()==9,"Expected exactly nine wrapper chunks");QStringList hashes;for(auto c:chunks)hashes<<hexHash(c.toObject()["sha256"]);const auto wanted=kimiWrapperManifest(h,spread,hexHash(src["v4FileSHA256"]),hexHash(src["v4ManifestSHA256"]),hashes);require(o==wanted&&raw==QJsonDocument(wanted).toJson(QJsonDocument::Compact),"Unknown or noncanonical v5 source/coordinate/operator contract");
    // Reconstruct exact canonical v4 parent identity from its embedded six original planes.
    const auto embeddedJson=QJsonDocument(kimiCapsuleManifest(hashes.mid(0,6))).toJson(QJsonDocument::Compact);
    require(digest(embeddedJson)==src["v4ManifestSHA256"].toString(),"Embedded original v4 manifest identity mismatch");
    QCryptographicHash embedded(QCryptographicHash::Sha256),expert(QCryptographicHash::Sha256);embedded.addData(kimiCapsulePrefix(embeddedJson));embedded.addData(embeddedJson);
    require(hashes[7]==KimiNormSHA,"Original BF16 norm pin mismatch");U64 off=64+n;m.headerBytes=off;const auto layout=kimiWrapperLayout(h);U64 expectedBytes=off;for(const auto&p:layout)expectedBytes+=p.bytes;require(expectedBytes==m.fileBytes,"Wrapper length differs from declared nine chunks");
    for(int i=0;i<layout.size();++i){const auto&p=layout[i];QCryptographicHash plane(QCryptographicHash::Sha256);for(U64 done=0;done<p.bytes;){report(pg,"Verifying wrapper "+p.name,done,p.bytes);const auto bytes=exact(f,off+done,qMin<U64>(MiB,p.bytes-done));plane.addData(bytes);if(i<6){expert.addData(bytes);embedded.addData(bytes);}else for(int j=0;j<bytes.size();j+=2){const auto x=qFromLittleEndian<quint16>(reinterpret_cast<const uchar*>(bytes.constData()+j));require((x&0x7f80)!=0x7f80,"Nonfinite BF16 wrapper word");}done+=U64(bytes.size());}
        require(QString::fromLatin1(plane.result().toHex())==hashes[i],"Wrapper chunk checksum mismatch");Tensor t;t.name=p.name;t.dtype=p.dtype;t.role=p.role;t.shape=p.dims;t.bytes=p.bytes;t.offset=off;t.unitBytes=i<6?1:2;t.elements=product(t.shape);t.layer=i<6?1:-1;t.expert=i<6?0:-1;t.scope=i<6?"Portable expert":"Portable wrapper";t.roleEvidence=i<6?"Pinned original expert physical plane":i==7?"Pinned original shared RMS norm":"Declared BF16 gather; original-adapter replay required";m.tensors<<t;off+=p.bytes;
    }
    require(off==m.fileBytes&&QString::fromLatin1(expert.result().toHex())==KimiRegionID&&QString::fromLatin1(embedded.result().toHex())==src["v4FileSHA256"].toString(),"Wrapper original expert parent or trailing payload mismatch");require(exact(f,0,64)==prefix&&exact(f,64,n)==raw,"Wrapper header changed while verifying");
    m.format="MOEX v5";m.architecture="Declared Kimi external residual wrapper";m.provenance="Embedded original expert and norm pins verified; gathered down/up source lineage needs parent replay. No target binding.";m.kimiResidualWrapper=true;m.archiveManifest=o;m.manifestHash=digest(raw);return m;
}
