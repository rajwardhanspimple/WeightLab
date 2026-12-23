// Small independently assembled v2 container: raw quantized bytes and positive
// scales; it is not a publisher checkpoint and is not used for inference.
void verifyQuantInterchange(const QString&tmp,const QString&floatArchive){
    auto newPath=[&](const QString&n){return QDir(tmp).filePath(n);};
    auto templateObj=loadModel(floatArchive).archiveManifest;auto source=templateObj["source"].toObject();
    source["precision"]="NVFP4";source["hidden"]=16;source["intermediate"]=32;templateObj["source"]=source;
    auto op=templateObj["contract"].toObject();op["quantization"]="e2m1-low-first+e4m3-block16+f32-weight-and-input-scales";templateObj["contract"]=op;
    QByteArray payload;QJsonArray chunks;QHash<QString,QByteArray> originals;int ordinal=0;
    auto add=[&](const QString&role,const QString&type,QJsonArray dims,QByteArray data){originals[role]=data;chunks.append(QJsonObject{{"role",role},{"dtype",type},{"shape",dims},{"offset",payload.size()},{"length",data.size()},{"sha256",QString::fromLatin1(QCryptographicHash::hash(data,QCryptographicHash::Sha256).toHex())}});payload+=data;};
    for(const auto&p:QStringList{"gate","up","down"}){int rows=p=="down"?16:32,cols=p=="down"?32:16;QByteArray bytes(rows*cols/2,0),scales(rows*cols/16,0);
        for(int j=0;j<bytes.size();++j)bytes[j]=char((j*37+ordinal*11)%256);
        for(int j=0;j<scales.size();++j)scales[j]=char(1+((j*13+ordinal*3)%126));
        add(p+".weight","U8",{rows,cols/2},bytes);add(p+".weight_scale","F8_E4M3",{rows,cols/16},scales);
        for(auto suffix:{".weight_scale_2",".input_scale"}){QByteArray scalar(4,0);float v=float(++ordinal)*.25f;quint32 bits;memcpy(&bits,&v,4);qToLittleEndian(bits,reinterpret_cast<uchar*>(scalar.data()));add(p+suffix,"F32",{1},scalar);}}
    templateObj["chunks"]=chunks;auto manifest=QJsonDocument(templateObj).toJson(QJsonDocument::Indented);QByteArray prefix(64,0);prefix.replace(0,8,QByteArray("MOEX\x02\0\0\0",8));qToLittleEndian<quint32>(quint32(manifest.size()),reinterpret_cast<uchar*>(prefix.data()+8));prefix.replace(12,32,QCryptographicHash::hash(manifest,QCryptographicHash::Sha256));const auto original=prefix+manifest+payload;
    auto in=newPath("quant-narrow.moex"),out=newPath("quant-roles.safetensors"),back=newPath("quant-original.moex");putNew(in,original);auto report=bridgeExpert(in,out);
    auto parsed=loadModel(out);auto blob=readBytes(out);assertTest(parsed.tensors.size()==12&&report["dependencies"].toArray().size()==12,"all 12 NVFP4 dependencies included");
    for(auto&t:parsed.tensors)assertTest(originals.contains(t.name)&&blob.mid(int(t.offset),int(t.bytes))==originals[t.name],"original bytes and scales for "+t.name);
    bridgeExpert(out,back);assertTest(readBytes(back)==original,"12-dependency quantized archive rebuilt, including noncanonical manifest whitespace");
}
