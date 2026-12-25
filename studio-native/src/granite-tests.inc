// Build a tiny packed control from existing independently generated stacked
// arrays. The references below are from the separate original arrays, never
// the fused address calculation under test.
void verifyGraniteFused(const QDir&fd,const QString&tmp){
    QDir dest(tmp);const auto source=fd.filePath("repacked.safetensors");const auto raw=readBytes(source);const auto model=loadModel(source);
    QMap<QString,Tensor> ts;for(const auto&t:model.tensors)ts[t.name]=t;
    const QString base="model.layers.0.",prefix=base+"mlp.experts.",p=base+"block_sparse_moe.";
    const auto gate=ts.value(prefix+"gate_proj.weight"),up=ts.value(prefix+"up_proj.weight"),down=ts.value(prefix+"down_proj.weight"),router=ts.value(base+"mlp.gate.weight");
    assertTest(gate.bytes==1152&&gate.shape==QVector<U64>{6,8,6}&&router.shape==QVector<U64>{6,6},"known split role references");
    const int stride=192;QByteArray combined;for(int slot=0;slot<6;++slot){combined+=raw.mid(int(gate.offset)+slot*stride,stride);combined+=raw.mid(int(up.offset)+slot*stride,stride);}
    auto make=[&](QString file,bool extra){QByteArray data;QJsonObject h;auto put=[&](QString name,QJsonArray shape,QByteArray bytes){
            int offset=data.size();h[name]=QJsonObject{{"dtype","F32"},{"shape",shape},{"data_offsets",QJsonArray{offset,offset+bytes.size()}}};data+=bytes;};
        put(p+"input_linear.weight",{6,16,6},combined);put(p+"output_linear.weight",{6,6,8},raw.mid(int(down.offset),int(down.bytes)));put(p+"router.layer.weight",{6,6},raw.mid(int(router.offset),int(router.bytes)));
        if(extra)put(p+"unrecognized_bias.weight",{1},QByteArray(4,0));
        QByteArray header=QJsonDocument(h).toJson(QJsonDocument::Compact),len(8,0);
        qToLittleEndian<quint64>(header.size(),reinterpret_cast<uchar*>(len.data()));putNew(file,len+header+data);};
    const QString packed=dest.filePath("granite-storage.safetensors");make(packed,false);auto b=readBinding(fd.filePath("repacked.binding.json"));b.sha=hashFile(packed);b.source["sha256"]=b.sha;
    const auto m=loadModel(packed);assertTest(!knownGraniteCandidate(m),"tiny lookalike does not qualify for publisher preset");
    auto mo=dest.filePath("granite-e4.moex");exportExpertMoex(m,b,4,mo);auto a=loadModel(mo);auto archive=readBytes(mo);
    QMap<QString,Tensor>plain{{"gate.weight",gate},{"up.weight",up},{"down.weight",down}};
    for(const auto&t:a.tensors)assertTest(archive.mid(int(t.offset),int(t.bytes))==raw.mid(int(plain[t.name].offset)+4*stride,stride),"fused slot #4 exact against independent original: "+t.name);
    auto reindex=reindexSlots(packed,b,0,4);assertTest(reindex.edits.size()==8,"fused router and both three-role families resolve");
    const auto so=dest.filePath("granite-exchanged.safetensors");auto staged=reindexSlots(packed,b,0,4,so,reindex.review);
    auto rebound=b;rebound.sha=staged.outputSha;rebound.source["sha256"]=rebound.sha;const auto m2=dest.filePath("granite-swapped-e0.moex");
    exportExpertMoex(loadModel(so),rebound,0,m2);auto second=loadModel(m2);const auto raw2=readBytes(m2);
    for(const auto&t:second.tensors)assertTest(raw2.mid(int(t.offset),int(t.bytes))==raw.mid(int(plain[t.name].offset)+4*stride,stride),"fused reindex moved entire donor role");
    const auto bad=dest.filePath("granite-unknown.safetensors");make(bad,true);auto invalid=b;invalid.sha=hashFile(bad);invalid.source["sha256"]=invalid.sha;bool refused=false;
    try{exportExpertMoex(loadModel(bad),invalid,0,dest.filePath("never-granite.moex"));}catch(...){refused=true;}assertTest(refused,"unknown Granite sidecars fail closed");
    // Verify calibrated router-row staging directly into block_sparse_moe.router.layer.weight
    QByteArray graniteCalRow(24,Qt::Uninitialized);
    for(int j=0;j<6;++j){const float v=float(0.05*(j+1)-0.12);quint32 bits;std::memcpy(&bits,&v,4);qToLittleEndian<quint32>(bits,reinterpret_cast<uchar*>(graniteCalRow.data()+j*4));}
    const QString gBeforeSha=QString::fromLatin1(QCryptographicHash::hash(raw.mid(int(router.offset)+3*24,24),QCryptographicHash::Sha256).toHex());
    const QString gAfterSha=QString::fromLatin1(QCryptographicHash::hash(graniteCalRow,QCryptographicHash::Sha256).toHex());
    const QJsonObject gReceipt{
        {"schema","weightlab.router-calibration-receipt/1"},
        {"status","calibrated"},
        {"routerUpdated",true},
        {"sourceSHA256",b.sha},
        {"layerIndex",b.layer},
        {"targetExpertIndex",3},
        {"routerTensorName",p+"router.layer.weight"},
        {"routerDtype","F32"},
        {"activationProvenance","granite-authentic-fixture/v1"},
        {"ridgeLambda",0.01},
        {"beforeRowSha256",gBeforeSha},
        {"afterRowSha256",gAfterSha}
    };
    const auto gPlan=stageCalibratedRouterRow(packed,b,3,graniteCalRow,gReceipt);
    assertTest(gPlan.tensorName=="model.layers.0.block_sparse_moe.router.layer.weight"&&gPlan.rowBytes==24,"Granite fused router row plan");
    const auto gOut=dest.filePath("granite-router-calibrated.safetensors");
    const auto gStaged=stageCalibratedRouterRow(packed,b,3,graniteCalRow,gReceipt,gOut,gPlan.review);
    assertTest(gStaged.outputSha==hashFile(gOut)&&loadModel(gOut).headerHash==m.headerHash,"Granite fused router row staged with exact header hash");
    refused=false;try{knownGraniteBinding(packed,0);}catch(...){refused=true;}assertTest(refused,"synthetic shapes cannot impersonate known publisher file");
}
