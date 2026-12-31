namespace {
QJsonObject archiveRef(const CoordinateExpert&w){
    return {{"archiveSHA256",w.sha},{"manifestSHA256",w.manifest},{"hidden",w.h},{"intermediate",w.f},{"dtype",w.dtype},{"layer",w.origin["layer"]},{"slot",w.origin["slot"]}};
}
struct ProjectedCapsule{CoordinateExpert w;QJsonObject meta;QByteArray prefix,json;QString fileHash;};
ProjectedCapsule makeProjected(const QString&src,const QString&rcv,int parity,const QString&expectedSource,const QString&expectedReceiver,const Progress&pg){
    const auto source=captureCoordinateExpert(src,{},pg),receiver=captureCoordinateExpert(rcv,{},pg);
    require((expectedSource.isEmpty()||source.sha==expectedSource)&&(expectedReceiver.isEmpty()||receiver.sha==expectedReceiver),"Reviewed archive pair changed");
    require(source.h==2*receiver.h&&source.f==2*receiver.f&&(parity==0||parity==1),"Need an even/odd map with source twice both widths");ProjectedCapsule out;out.w=coordinateBank(source,receiver.h,receiver.f,parity,pg);
    const auto&w=out.w;const QJsonArray ffh{w.f,w.h},hff{w.h,w.f};int offset=0;QJsonArray chunks;
    auto put=[&](QString role,const QByteArray&bytes,QJsonArray sh){chunks<<QJsonObject{{"role",role},{"dtype",source.dtype},{"offset",offset},{"length",bytes.size()},{"shape",sh},{"sha256",digest(bytes)}};offset+=bytes.size();};
    put("gate.weight",w.gate,ffh);put("up.weight",w.up,ffh);put("down.weight",w.down,hff);
    out.meta={{"schema","weightlab.moex/3"},{"profile",DerivationProfile},{"source",archiveRef(source)},{"receiver",archiveRef(receiver)},{"map",derivedAxes(w.h,w.f,parity)},{"chunks",chunks},{"basisCorrespondence","unknown"},{"router","not included"},{"training",false},{"canStage",false}};
    out.json=QJsonDocument(out.meta).toJson(QJsonDocument::Compact);out.prefix=QByteArray(64,0);std::memcpy(out.prefix.data(),"MOEX\x03",5);qToLittleEndian<quint32>(quint32(out.json.size()),reinterpret_cast<uchar*>(out.prefix.data()+8));std::memcpy(out.prefix.data()+12,rawHash(out.json).constData(),32);
    QCryptographicHash hasher(QCryptographicHash::Sha256);for(const QByteArray*b:{&out.prefix,&out.json,&out.w.gate,&out.w.up,&out.w.down})hasher.addData(*b);out.fileHash=QString::fromLatin1(hasher.result().toHex());return out;
}
QJsonObject projectedReceipt(const Model&m,const QString&entire,bool replay){
    return {{"schema","weightlab.projected-expert-receipt/1"},{"fileSHA256",entire},{"bytes",double(m.fileBytes)},{"manifestSHA256",m.manifestHash},{"manifest",m.archiveManifest},{"originalPairReplay",replay},{"sourceWordsVerified",replay},{"basisCorrespondence","unknown"},{"checkpointModified",false},{"canStage",false},{"scope","Three derived SwiGLU matrices only. No router or evidence of shared coordinates, useful skill or model quality."}};
}
bool entryPresent(const QString&p){const QFileInfo i(p);return i.exists()||i.isSymLink();}
}
QJsonObject exportProjectedExpert(const QString&source,const QString&receiver,int parity,const QString&destination,const QString&es,const QString&er,const Progress&pg){
    require(destination.endsWith(".moex",Qt::CaseInsensitive)&&!entryPresent(destination),"Choose a new .moex path; no overwrite");
    auto derived=makeProjected(source,receiver,parity,es,er,pg);QTemporaryFile temp(QFileInfo(destination).absolutePath()+"/.weightlab-projected-XXXXXX");require(temp.open(),"Cannot create local private stage");
    for(const QByteArray*p:{&derived.prefix,&derived.json,&derived.w.gate,&derived.w.up,&derived.w.down}){report(pg,"Writing derived operator",temp.pos(),64*MiB);require(temp.write(*p)==p->size(),"Cannot write derived capsule");}
    require(temp.flush(),"Could not flush derived capsule");const QString path=temp.fileName();temp.close();const auto check=loadModel(path,pg);
    require(check.derivedOperator&&!check.verifiedArchive&&!check.editableCheckpoint()&&check.archiveManifest==derived.meta&&hashFile(path,pg)==derived.fileHash,"Derived capsule stage replay differs");
    auto receipt=projectedReceipt(check,derived.fileHash,true);report(pg,"Committing new projected expert",1,1);
    require(!entryPresent(destination)&&temp.rename(destination),"Destination appeared or commit failed; no overwrite");temp.setAutoRemove(false);return receipt;
}
QJsonObject verifyProjectedExpert(const QString&derived,const QString&source,const QString&receiver,const Progress&pg){
    QFile in(derived);require(in.open(QIODevice::ReadOnly),readError(derived));auto opened=readModelOpen(in,derived,pg);require(opened.derivedOperator,"Select a derived MOEX v3 operator");
    const auto o=opened.archiveManifest;auto made=makeProjected(source,receiver,o["map"].toObject()["hiddenOffset"].toInt(-1),o["source"].toObject()["archiveSHA256"].toString(),o["receiver"].toObject()["archiveSHA256"].toString(),pg);
    require(o==made.meta&&exact(in,0,64)==made.prefix&&exact(in,64,made.json.size())==made.json,"Derived header disagrees with regenerated original pair");const QByteArray* parts[]{&made.w.gate,&made.w.up,&made.w.down};
    for(int i=0;i<3;i++){const auto&t=opened.tensors[i];require(exact(in,t.offset,t.bytes)==*parts[i],"Derived coefficients disagree with original source words");}
    require(U64(in.size())==opened.fileBytes&&hashSegment(in,0,opened.fileBytes,nullptr,nullptr,pg,"Rechecking complete projection")==made.fileHash,"Projection changed during readback");return projectedReceipt(opened,made.fileHash,true);
}
QJsonObject probeProjectedExpert(const QString&derived,const QString&inputs,const Progress&pg){
    QFile in(derived);require(in.open(QIODevice::ReadOnly),readError(derived));const auto m=readModelOpen(in,derived,pg);require(m.derivedOperator,"Choose a derived MOEX v3 operator");const auto o=m.archiveManifest,ref=o["receiver"].toObject();CoordinateExpert w;w.h=ref["hidden"].toInt();w.f=ref["intermediate"].toInt();w.dtype=o["source"].toObject()["dtype"].toString();w.unit=safeType(w.dtype).unit;
    QCryptographicHash stream(QCryptographicHash::Sha256);const auto header=exact(in,0,m.headerBytes);require(digest(header)==m.headerHash,"Derived header changed");stream.addData(header);QByteArray*parts[]{&w.gate,&w.up,&w.down};
    const auto chunks=o["chunks"].toArray();for(int i=0;i<3;i++){const auto&t=m.tensors[i];*parts[i]=exact(in,t.offset,t.bytes);require(digest(*parts[i])==chunks[i].toObject()["sha256"].toString(),"Derived chunk changed");stream.addData(*parts[i]);}
    const auto fileHash=QString::fromLatin1(stream.result().toHex());require(U64(in.size())==m.fileBytes&&hashSegment(in,0,m.fileBytes,nullptr,nullptr,pg,"Confirming complete derived payload")==fileHash,"Derived capsule changed during capture");
    QStringList labels;QVector<QVector<double>> xs;QString inputHash;readProbeInputs(w.h,inputs,labels,xs,inputHash);QJsonArray rows;for(int i=0;i<xs.size();i++){QJsonArray ys;for(auto v:coordinateForward(w,xs[i],pg))ys<<v;rows<<QJsonObject{{"label",labels[i]},{"output",ys}};}
    return {{"schema","weightlab.projected-expert-probe/1"},{"fileSHA256",fileHash},{"manifestSHA256",m.manifestHash},{"originalPairReplay",false},{"inputSHA256",inputHash.isEmpty()?QJsonValue(QJsonValue::Null):QJsonValue(inputHash)},{"vectors",rows},{"scope","Isolated derived operator; payload verified, parent archives not independently replayed, no full model/router or skill claim."}};
}
