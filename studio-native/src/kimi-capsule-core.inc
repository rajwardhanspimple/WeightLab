namespace {
struct KimiCapsuleCapture{Model model;KimiRegion region;QString fileSHA;};
KimiCapsuleCapture captureKimiCapsule(const QString&path,const QString&expected,const Progress&pg){
    QFile f(path);require(f.open(QIODevice::ReadOnly),readError(path));auto m=readModelOpen(f,path,pg);require(m.kimiLatentCapsule&&(expected.isEmpty()||expected==m.manifestHash),"Choose the verified pinned v4 capsule; opened identity may have changed");
    auto src=m.archiveManifest["source"].toObject();auto chunks=m.archiveManifest["chunks"].toArray();KimiRegion r;r.sourceDigest=src["rangeSHA256"].toString();r.indexDigest=src["indexSHA256"].toString();r.configDigest=src["configSHA256"].toString();r.headerDigest=src["rawHeaderSHA256"].toString();
    auto header=exact(f,0,m.headerBytes);require(digest(header)==m.headerHash&&digest(header.mid(64))==m.manifestHash&&header.left(64)==kimiCapsulePrefix(header.mid(64))&&object(header.mid(64))==m.archiveManifest,"V4 header changed during capture");QCryptographicHash fileHash(QCryptographicHash::Sha256),range(QCryptographicHash::Sha256);fileHash.addData(header);
    for(int k=0;k<3;++k){KimiStoredMatrix p;p.name=QString("w%1").arg(k+1);p.rows=k==1?3584:3072;p.cols=k==1?3072:3584;
        for(int s=0;s<2;++s){const int i=2*k+s;auto c=chunks[i].toObject();const auto&t=m.tensors[i];const auto raw=exact(f,t.offset,t.bytes);require(digest(raw)==c["sha256"].toString(),"V4 plane changed during capture");fileHash.addData(raw);range.addData(raw);if(s){p.scales=raw;p.scaleHash=c["sha256"].toString();p.scaleStart=c["sourceBegin"].toString().toULongLong();}else{p.packed=raw;p.packedHash=c["sha256"].toString();p.packedStart=c["sourceBegin"].toString().toULongLong();}report(pg,"Capturing v4 "+t.name,i+1,6);}
        r.matrix<<p;
    }require(QString::fromLatin1(range.result().toHex())==KimiRegionID&&U64(f.size())==m.fileBytes&&digest(exact(f,0,m.headerBytes))==m.headerHash,"V4 source identity changed");return{std::move(m),std::move(r),QString::fromLatin1(fileHash.result().toHex())};
}
QJsonObject kimiCapsuleReceipt(const KimiCapsuleCapture&c,bool replay){
    return {{"schema","weightlab.kimi-latent-capsule-receipt/1"},{"manifestSHA256",c.model.manifestHash},{"fileSHA256",c.fileSHA},{"fileBytes",QString::number(c.model.fileBytes)},{"manifest",c.model.archiveManifest},{"pinnedRangeMatched",true},{"localOriginalReplay",replay},{"wholeShardVerified",false},{"checkpointVerified",false},{"checkpointModified",false},{"canStage",false},{"training",false},{"scope","Standalone six-plane source storage and declared latent SiTU contract. Local-original replay is separate; no external basis, quantized-runtime parity, router or target quality."}};
}
}
QJsonObject exportKimiCapsule(const KimiRegion&r,const QString&dst,const Progress&pg){
    require(dst.endsWith(".moex",Qt::CaseInsensitive)&&!entryPresent(dst),"Choose a new .moex path; no overwrite");
    require(r.sourceDigest==KimiRegionID&&r.matrix.size()==3&&r.indexDigest==kimiIndexPin()&&r.configDigest=="d95037631e3f23bf527a9f476f25209b231b46853a84877b9c56d5672b8d1202"&&r.headerDigest=="b91d17c110908e42f20e36949c0267fa43248364201a81a6db57dace3bf29776","Expected authenticated pinned original Kimi range");
    const auto layout=kimiCapsuleLayout();QStringList hashes;QVector<QByteArray> payload;QCryptographicHash source(QCryptographicHash::Sha256);
    for(int k=0;k<3;++k){auto&m=r.matrix[k];require(m.rows==(k==1?3584:3072)&&m.cols==(k==1?3072:3584)&&m.name==QString("w%1").arg(k+1),"Wrong Kimi matrix geometry");
        for(int s=0;s<2;++s){const auto&p=layout[2*k+s];auto bytes=s?m.scales:m.packed;const auto h=s?m.scaleHash:m.packedHash;require(U64(bytes.size())==p.bytes&&(s?m.scaleStart:m.packedStart)==p.original&&digest(bytes)==h,"Kimi matrix plane changed");source.addData(bytes);hashes<<h;payload<<bytes;}}
    require(QString::fromLatin1(source.result().toHex())==KimiRegionID,"Original six-plane payload digest mismatch");
    const auto manifest=kimiCapsuleManifest(hashes);const auto raw=QJsonDocument(manifest).toJson(QJsonDocument::Compact),prefix=kimiCapsulePrefix(raw);QTemporaryFile temp(QFileInfo(dst).absolutePath()+"/.weightlab-kimi-v4-XXXXXX");require(temp.open(),"Cannot create local stage");
    QCryptographicHash whole(QCryptographicHash::Sha256);auto put=[&](const QByteArray&b){report(pg,"Staging a new Kimi capsule",U64(temp.pos()),64+raw.size()+KimiEnd-KimiBegin);require(temp.write(b)==b.size(),"Cannot write capsule stage");whole.addData(b);};put(prefix);put(raw);for(auto&b:payload)put(b);
    require(temp.flush(),"Cannot flush new Kimi capsule");const auto tmp=temp.fileName();temp.close();auto check=captureKimiCapsule(tmp,{},pg);
    require(check.model.archiveManifest==manifest&&check.fileSHA==QString::fromLatin1(whole.result().toHex())&&!check.model.editableCheckpoint()&&!check.model.verifiedArchive,"V4 stage verification mismatch");
    report(pg,"Committing new Kimi capsule",1,1);require(!entryPresent(dst)&&temp.rename(dst),"Destination appeared or commit failed; no overwrite");temp.setAutoRemove(false);return kimiCapsuleReceipt(check,true);
}
QJsonObject inspectKimiCapsule(const QString&path,const Progress&pg){return kimiCapsuleReceipt(captureKimiCapsule(path,{},pg),false);}
QJsonObject verifyKimiCapsule(const QString&path,const KimiRegion&original,const Progress&pg){
    auto c=captureKimiCapsule(path,{},pg);require(original.sourceDigest==KimiRegionID&&original.indexDigest==c.region.indexDigest&&original.configDigest==c.region.configDigest&&original.headerDigest==c.region.headerDigest&&original.matrix.size()==3,"Local original metadata does not match v4 source");
    for(int i=0;i<3;++i){auto&a=c.region.matrix[i];auto&b=original.matrix[i];require(a.name==b.name&&a.rows==b.rows&&a.cols==b.cols&&a.packedStart==b.packedStart&&a.scaleStart==b.scaleStart&&a.packed==b.packed&&a.scales==b.scales,"Local original range or role differs");}
    return kimiCapsuleReceipt(c,true);
}
QJsonObject probeKimiCapsule(const QString&path,const QString&file,const QString&expected,const Progress&pg){
    auto c=captureKimiCapsule(path,expected,pg);return probeKimiLatent(c.region,file,pg);
}
void verifyKimiV4SyntheticGuards(const QString&directory){
    // This deliberately forged internally consistent container is NOT a genuine source.
    // A manifest and per-plane digests alone must not establish the pinned original bytes.
    const auto layout=kimiCapsuleLayout();QStringList hashes;QVector<QByteArray> zeros;for(const auto&p:layout){zeros<<QByteArray(int(p.bytes),0);hashes<<digest(zeros.last());}
    const auto ordinary=kimiCapsuleManifest(hashes);
    auto refuse=[&](QJsonObject manifest,const QString&expected,int alteredEncoding=0){QTemporaryFile tmp(QDir(directory).filePath(".weightlab-v4-control-XXXXXX"));require(tmp.open(),"Cannot create v4 test control");auto raw=QJsonDocument(manifest).toJson(QJsonDocument::Compact);if(alteredEncoding==1)raw=QByteArray("{\"canStage\":true,")+raw.mid(1);else if(alteredEncoding==2)raw.prepend(" ");auto prefix=kimiCapsulePrefix(raw);require(tmp.write(prefix)==prefix.size()&&tmp.write(raw)==raw.size(),"Control header write failed");for(auto&b:zeros)require(tmp.write(b)==b.size(),"Control payload write failed");require(tmp.flush(),"Control flush failed");auto file=tmp.fileName();tmp.close();bool refused=false;try{(void)loadModel(file);}catch(const std::exception&e){refused=QString::fromUtf8(e.what()).contains(expected);}require(refused,"V4 counterfeited source was not specifically refused");};
    refuse(ordinary,"V4 aggregate payload does not match pinned original");
    refuse(ordinary,"Duplicate JSON key",1);
    refuse(ordinary,"canonical unique-key compact JSON",2);
    auto bad=ordinary;bad["canStage"]=true;refuse(bad,"Unsupported v4 pinned source");
    bad=ordinary;auto op=bad["operator"].toObject();op["gateBeta"]=1;bad["operator"]=op;refuse(bad,"Unsupported v4 pinned source");
}
