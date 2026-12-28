namespace {
const QString bridgeTag="weightlab.expert-safetensors/1",keyTag="weightlab.interchange",keyHeader="weightlab.moex_v2_prefix_b64",keyArchive="weightlab.moex_v2_sha256";
QByteArray bridgePrefix(QFile&f,U64 size){
    require(size>=65&&size<=MiB+64,"Original MOEX v2 prefix exceeds bound");
    return exact(f,0,size);
}
QJsonObject bridgeMetadata(QFile&file,const Model&model){
    require(model.headerBytes>8&&model.headerBytes<=2*MiB,"Not a bounded expert interchange header");
    auto meta=object(exact(file,8,model.headerBytes-8)).value("__metadata__").toObject();
    require(meta[keyTag]==bridgeTag&&meta[keyHeader].isString()&&meta[keyArchive].isString(),"Missing preserved expert provenance; an ordinary checkpoint cannot be restored as an archive");return meta;
}
QByteArray bridgeOriginalPrefix(const QJsonObject&meta){
    auto encoded=meta[keyHeader].toString().toLatin1();require(encoded.size()<=int((MiB+67)*4/3+4),"Oversized embedded MOEX header");
    auto prefix=QByteArray::fromBase64(encoded);require(prefix.toBase64()==encoded&&prefix.size()>=65&&prefix.size()<=int(MiB)+64,"Invalid embedded MOEX prefix encoding");
    require(prefix.left(8)==QByteArray("MOEX\x02\0\0\0",8)&&qFromLittleEndian<quint32>(reinterpret_cast<const uchar*>(prefix.constData()+8))==quint32(prefix.size()-64)&&rawHash(prefix.mid(64))==prefix.mid(12,32),"Embedded MOEX v2 header identity mismatch");return prefix;
}
}
QJsonObject bridgeExpert(const QString&input,const QString&out,const QString&expectedHeader,const Progress&pg){
    require(!out.isEmpty()&&!QFileInfo::exists(out)&&!QFileInfo(out).isSymLink()&&QFileInfo(input).absoluteFilePath()!=QFileInfo(out).absoluteFilePath(),"Destination exists or is input; choose a new file");
    QFile src(input);require(src.open(QIODevice::ReadOnly)&&src.size()>8&&U64(src.size())<=128*MiB,"Expected a local expert file no larger than 128 MiB");
    const bool unpack=exact(src,0,4)=="MOEX";require(out.endsWith(unpack?".safetensors":".moex",Qt::CaseInsensitive),"Choose the correct output extension");
    if(!unpack){auto n=qFromLittleEndian<quint64>(reinterpret_cast<const uchar*>(exact(src,0,8).constData()));require(n>1&&n<2*MiB,"Not a bounded expert interchange header");}
    const auto m=readModelOpen(src,input,pg);require(expectedHeader.isEmpty()||expectedHeader==m.headerHash,"Selected input header changed; reopen");
    require(unpack?m.verifiedArchive:m.format=="SafeTensors","Expected a verified MOEX v2 or labeled expert interchange");
    QString inputSha=hashSegment(src,0,m.fileBytes,nullptr,nullptr,pg,"Pinning interchange input"),originalSha;QByteArray prefix;QJsonObject metadata,manifest;QVector<Tensor>orderedTensors;QJsonArray chunks;
    if(unpack){prefix=bridgePrefix(src,m.headerBytes);originalSha=inputSha;metadata={{keyTag,bridgeTag},{keyHeader,QString::fromLatin1(prefix.toBase64())},{keyArchive,originalSha}};manifest=m.archiveManifest;orderedTensors=m.tensors;}
    else{metadata=bridgeMetadata(src,m);originalSha=hexHash(metadata[keyArchive]);prefix=bridgeOriginalPrefix(metadata);manifest=object(prefix.mid(64));auto roles=manifest["chunks"].toArray();
        require((roles.size()==3||roles.size()==12)&&m.tensors.size()==roles.size(),"Incomplete or unexpected expert dependencies");QHash<QString,Tensor>byName;for(const auto&t:m.tensors)byName.insert(t.name,t);
        for(const auto&v:roles){const auto ch=v.toObject();const auto name=ch["role"].toString();require(byName.contains(name),"Missing or duplicate named expert role");auto t=byName.take(name);
            require(ch["dtype"]==t.dtype&&shape(ch["shape"])==t.shape&&integer(ch["length"],1,MaxExactJson,"chunk length")==t.bytes,"Repacked dtype, shape or byte length changed: "+name);orderedTensors<<t;}}
    chunks=manifest["chunks"].toArray();require(chunks.size()==orderedTensors.size(),"Wrong dependency count");
    QVector<QPair<QString,QByteArray>> header{{"__metadata__",QJsonDocument(metadata).toJson(QJsonDocument::Compact)}};U64 size=0;QJsonArray rows;
    for(const auto&t:orderedTensors){const U64 end=add(size,t.bytes,"expert interchange");header.append({t.name,QJsonDocument(QJsonObject{{"dtype",t.dtype},{"shape",shapeJson(t.shape)},{"data_offsets",QJsonArray{double(size),double(end)}}}).toJson(QJsonDocument::Compact)});size=end;}
    require(size>0&&size<=120*MiB,"Interchange payload exceeds 120 MiB");
    QTemporaryFile stage(QFileInfo(out).absolutePath()+"/.weightlab-interchange-XXXXXX");require(stage.open(),"Cannot create interchange stage");
    if(unpack){auto hdr=ordered(header);while(hdr.size()%8)hdr.append(' ');require(U64(hdr.size())<=2*MiB-8,"Interchange header exceeds bound");
        QByteArray little(8,0);qToLittleEndian<quint64>(quint64(hdr.size()),reinterpret_cast<uchar*>(little.data()));require(stage.write(little)==8&&stage.write(hdr)==hdr.size(),"Cannot write SafeTensors header");}
    else require(stage.write(prefix)==prefix.size(),"Cannot restore original MOEX prefix");
    for(int i=0;i<orderedTensors.size();++i){const auto&t=orderedTensors[i];const QString sha=hexHash(chunks[i].toObject()["sha256"]);require(hashSegment(src,t.offset,t.bytes,nullptr,&stage,pg,"Copying dependency "+t.name)==sha,"Expert dependency bytes changed: "+t.name);
        rows.append(QJsonObject{{"role",t.name},{"dtype",t.dtype},{"shape",shapeJson(t.shape)},{"bytes",QString::number(t.bytes)},{"sha256",sha}});}
    require(U64(src.size())==m.fileBytes&&hashSegment(src,0,m.fileBytes,nullptr,nullptr,pg,"Rechecking interchange input")==inputSha,"Input changed during interchange");
    require(stage.flush(),"Interchange flush failed");const QString tmp=stage.fileName();stage.close();QFile check(tmp);require(check.open(QIODevice::ReadOnly),"Cannot reopen staged output");
    const auto verified=readModelOpen(check,tmp,pg);const QString outputSha=hashSegment(check,0,verified.fileBytes,nullptr,nullptr,pg,"Verifying interchange output");
    if(unpack){require(verified.format=="SafeTensors"&&bridgeMetadata(check,verified)==metadata&&verified.tensors.size()==rows.size(),"Staged interchange metadata mismatch");
        QHash<QString,Tensor>byName;for(const auto&t:verified.tensors)byName.insert(t.name,t);
        for(const auto&v:rows){auto r=v.toObject();QString name=r["role"].toString();require(byName.contains(name),"Staged dependency missing");auto t=byName.take(name);
            require(t.dtype==r["dtype"].toString()&&shapeJson(t.shape)==r["shape"].toArray()&&hashSegment(check,t.offset,t.bytes,nullptr,nullptr,pg,"Verifying role "+name)==r["sha256"].toString(),"Staged dependency mismatch: "+name);}}
    else require(verified.verifiedArchive&&outputSha==originalSha,"Restored archive is not byte-identical to the original");
    check.close();report(pg,"Committing new expert interchange",1,1);
    require(!QFileInfo::exists(out)&&!QFileInfo(out).isSymLink()&&stage.rename(out),"Destination appeared or could not be created; no overwrite");stage.setAutoRemove(false);
    return {{"schema","weightlab.expert-interchange-receipt/1"},{"direction",unpack?"MOEX v2 to standalone SafeTensors":"standalone SafeTensors to original MOEX v2"},{"inputSHA256",inputSha},{"outputSHA256",outputSha},{"originalMoexSHA256",originalSha},{"manifestSHA256",QString::fromLatin1(prefix.mid(12,32).toHex())},{"dependencies",rows},{"payloadBytes",QString::number(size)},{"scope","Exact stored expert roles only; no cast, model graft, new binding, publisher authentication or quality inference."}};
}
