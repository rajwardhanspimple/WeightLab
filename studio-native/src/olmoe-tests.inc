// Small, explicitly authored source. Never label these synthetic bytes as publisher weights.
void verifyExportOnlyProfile(const QDir&fixtures,const QString&temp){
    QDir out(temp);auto src=fixtures.filePath("small.safetensors");auto original=loadModel(src);auto classic=readBinding(fixtures.filePath("small.binding.json"));
    auto declared=classic.source;declared["profile"]="swiglu-export-only-v1";declared["router"]="softmax-topk-no-renorm";declared["checkpoint"]="synthetic/declared-shard-only";
    QString file=out.filePath("archival.binding.json");putNew(file,QJsonDocument(declared).toJson());auto b=readBinding(file);
    auto a=out.filePath("archival.moex"),portable=out.filePath("archival.safetensors"),back=out.filePath("archival-back.moex");auto saved=exportExpertMoex(original,b,0,a);
    auto m=loadModel(a);assertTest(m.verifiedArchive&&m.canProbe()&&m.archiveManifest["source"].toObject()["router"]=="softmax-topk-no-renorm"&&m.archiveManifest["contract"].toObject()["router"]=="source-description-only","Export-only router contract preserved");
    auto ra=probeExpert(a),regular=probeExpert(fixtures.filePath("small-e0.moex"));assertTest(ra["probes"]==regular["probes"],"Identical stored expert probes when only archival source declaration differs");
    bridgeExpert(a,portable);bridgeExpert(portable,back);assertTest(hashFile(back)==saved.fileHash&&!loadModel(portable).editableCheckpoint(),"Portable archive closure and no checkpoint binding on the capsule");
    auto proposed=transferExpert(back,src,classic,1);assertTest(!proposed.allowed&&proposed.reason.contains("Export-only"),"Restored/archive source cannot stage in a target");
    assertTest(!transferExpert(fixtures.filePath("small-e0.moex"),src,b,1).allowed,"Export-only target cannot accept a foreign archive");
    for(bool redirect:{false,true}){bool refused=false;try{reindexSlots(src,b,0,1,{}, {},{},redirect);}catch(const std::exception&e){refused=QString::fromUtf8(e.what()).contains("export-only");}assertTest(refused,"No reader-only router staging");}
    bool wrong=false;try{exportOlmoeShard(src,src,src,12,3,out.filePath("not-publisher.moex"));}catch(...){wrong=true;}assertTest(wrong&&!out.exists("not-publisher.moex"),"Synthetic valid weights cannot impersonate the pinned publisher metadata");
}
