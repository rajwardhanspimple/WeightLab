// One pinned publisher revision and one exact header. No tensor payload is opened.
// A descriptor or declared role is not a learned basis, a graph, or a transplant.
Model readKimiReference(const QString&path,const Progress&pg){
    QFile f(path);require(f.open(QIODevice::ReadOnly)&&f.read(8)==QByteArray("MOEX\x02\0\0\0",8),"Reference must be a native .moex v2 expert");f.close();
    auto r=loadModel(path,pg);require(r.verifiedArchive,"Reference is not a verified .moex v2 expert");return r;
}
KimiMetadata readKimiMetadata(const CatalogData&c,const QString&configPath,const QString&headerPath,const Progress&progress){
    report(progress,"Checking pinned Kimi index",0,4);
    require(c.indexHash==kimiIndexPin()&&c.shards.size()==96,"Expected the exact pinned Kimi K3.1-Pro 96-shard index");
    auto read=[&](const QString&path,int size,const QString&expected,QString&sha){
        report(progress,"Reading pinned Kimi config",1,4);
        QFile f(path);require(f.open(QIODevice::ReadOnly)&&f.size()==size,"Expected exact pinned local metadata file length");
        auto raw=f.readAll();
        report(progress,"Hashing pinned Kimi config",1,4);
        sha=digest(raw);require(raw.size()==size&&sha==expected,"Metadata file differs from pinned Kimi source");
        report(progress,"Validating pinned Kimi config",1,4);
        return object(raw);
    };
    KimiMetadata m;m.text=read(configPath,7303,"d95037631e3f23bf527a9f476f25209b231b46853a84877b9c56d5672b8d1202",m.configSHA)["text_config"].toObject();
    report(progress,"Reading Kimi shard-02 header",2,4);
    QFile h(headerPath);require(h.open(QIODevice::ReadOnly),"Cannot open local Kimi shard-02 header");
    QByteArray header;
    if(h.size()==818696)header=h.read(818696);
    else {auto prefix=h.read(8);require(prefix.size()==8&&qFromLittleEndian<quint64>(reinterpret_cast<const uchar*>(prefix.constData()))==818696&&h.size()>=818704,"Expected raw pinned shard-02 JSON or its SafeTensors prefix and header");header=h.read(818696);}
    report(progress,"Hashing Kimi shard-02 header",2,4);
    m.headerSHA=digest(header);require(header.size()==818696&&m.headerSHA=="b91d17c110908e42f20e36949c0267fa43248364201a81a6db57dace3bf29776","Shard-02 header differs from pinned Kimi source");
    report(progress,"Validating Kimi shard-02 header",3,4);
    m.header=object(header);m.headerSize=818696;
    report(progress,"Verified Kimi metadata",4,4);
    return m;
}
QJsonObject kimiExpertPreflight(const CatalogData&c,const KimiMetadata&m,int layer,int expert,const Model*reference){
    require(c.indexHash==kimiIndexPin()&&layer>=m.text["first_k_dense_replace"].toInt()&&layer<m.text["num_hidden_layers"].toInt()&&expert>=0&&expert<m.text["num_experts"].toInt(),"Choose a routed Kimi layer 1–92 and expert 0–895");
    const auto t=m.text;const int residual=t["hidden_size"].toInt(),latent=t["routed_expert_hidden_size"].toInt(),ff=t["moe_intermediate_size"].toInt();
    const auto q=t["quantization_config"].toObject()["config_groups"].toObject()["group_0"].toObject();
    const auto w=q["weights"].toObject();
    require(residual==7168&&latent==3584&&ff==3072&&q["format"]=="mxfp4-pack-quantized"&&w["group_size"].toInt()==32,"Unsupported Kimi profile; cannot infer width or packing");
    QJsonObject profile{{"residualWidth",residual},{"routedLatentWidth",latent},{"intermediateWidth",ff},{"routedExperts",t["num_experts"]},
        {"sharedExperts",t["num_shared_experts"]},{"topK",t["num_experts_per_token"]},{"routerActivation",t["moe_router_activation_func"]},
        {"declaredActivation",t["hidden_act"]},{"latentNormDeclared",t["latent_moe_use_norm"]},{"packedFormat",q["format"]},
        {"bits",w["num_bits"]},{"scaleGroup",w["group_size"]},{"scaleStorage",w["scale_dtype"]}};
    QString p=QString("language_model.model.layers.%1.block_sparse_moe.").arg(layer),e=p+QString("experts.%1.").arg(expert);
    QJsonArray records;int verified=0,ownKnown=0;U64 expertBytes=0;
    auto append=[&](const QString&name,const QString&role,const QString&dtype,QJsonArray expectedShape,bool own){
        auto k=c.byName.constFind(name);require(k!=c.byName.cend(),"Missing indexed role: "+name);
        const QString shard=c.shards[c.entries[k.value()].shard];QJsonObject r{{"role",role},{"tensor",name},{"indexedShard",shard},{"expertLocal",own},{"evidence","index name only"},
            {"storedShape",QJsonValue::Null},{"dtype",QJsonValue::Null},{"absoluteStart",QJsonValue::Null},{"absoluteEndExclusive",QJsonValue::Null}};
        if(shard=="model-00002-of-000096.safetensors"){
            const auto h=m.header[name].toObject();auto s=h["shape"].toArray(),a=h["data_offsets"].toArray();
            require(h["dtype"].toString()==dtype&&s==expectedShape&&a.size()==2,"Unexpected shape, type or range in pinned header: "+name);
            U64 lo=integer(a[0],0,MaxExactJson,"metadata start"),hi=integer(a[1],0,MaxExactJson,"metadata end");
            U64 bytes=dtype=="F32"?4:dtype=="BF16"?2:1;for(auto x:s)bytes=multiply(bytes,integer(x,1,100000,"positive stored shape"),"metadata width");
            require(hi>=lo&&hi-lo==bytes,"Stored tensor extent conflicts with shape");
            r["evidence"]="name + pinned stored descriptor (no tensor bytes read)";r["storedShape"]=s;r["dtype"]=dtype;
            r["absoluteStart"]=QString::number(8+m.headerSize+lo);r["absoluteEndExclusive"]=QString::number(8+m.headerSize+hi);r["lengthBytes"]=QString::number(bytes);verified++;if(own){expertBytes+=bytes;++ownKnown;}
        }records<<r;
    };
    append(p+"gate.weight","Router matrix","BF16",{896,residual},false);
    append(p+"gate.e_score_correction_bias","Router correction","F32",{896},false);
    append(p+"routed_expert_down_proj.weight","Routed latent down projection","BF16",{latent,residual},false);
    append(p+"routed_expert_norm.weight","Routed latent norm","BF16",{latent},false);
    append(p+"routed_expert_up_proj.weight","Routed latent up projection","BF16",{residual,latent},false);
    for(int n=1;n<=3;n++){
        const int rows=n==2?latent:ff,cols=n==2?ff:latent;const auto part=QString("w%1.").arg(n);
        append(e+part+"weight_packed",part+"packed weights","U8",{rows,cols/2},true);
        append(e+part+"weight_scale",part+"group scales","U8",{rows,cols/w["group_size"].toInt()},true);
    }
    QJsonObject comparison{{"referenceLoaded",reference!=nullptr},{"canStage",false},{"basisCorrespondence","not established"},
        {"operatorEquivalence","not established"},{"routerAcceptance","not measured"}};
    QJsonArray blockers{"Metadata only: no donor payload, whole-shard identity, or calibrated hidden coordinates have been verified.",
        "The six expert tensors omit the separate shared routed latent projections and norm.",
        "Kimi declares situ and group-32 MXFP4. The native v2 expert binding accepts swiglu-v1 float or its distinct group-16 NVFP4 contract; these are not interchangeable.",
        "An index and header cannot establish router acceptance or a change in model quality."};
    if(reference){require(reference->verifiedArchive&&!reference->stale,"Reference must be a freshly verified native .moex v2 archive");const auto b=reference->archiveManifest["source"].toObject();
        comparison["referenceManifestSHA256"]=reference->manifestHash;comparison["referenceCheckpoint"]=b["checkpoint"];comparison["referenceProfile"]=b["profile"];
        comparison["referencePrecision"]=b["precision"];comparison["referenceHidden"]=b["hidden"];comparison["referenceIntermediate"]=b["intermediate"];
        comparison["referenceTopK"]=b["topK"];comparison["referenceRouter"]=b["router"];comparison["referenceLayer"]=b["layer"];comparison["referenceSlot"]=reference->archiveManifest["slot"];
        comparison["latentWidthMatchesReference"]=latent==b["hidden"].toInt();comparison["intermediateMatchesReference"]=ff==b["intermediate"].toInt();
        if(!comparison["latentWidthMatchesReference"].toBool()||!comparison["intermediateMatchesReference"].toBool())blockers<<"Stored expert dimensions also differ from the selected reference.";
    }
    return {{"schema","weightlab.kimi-expert-preflight/1"},{"revision","80aff651e9b2d2f5b9f70f92a0a7a77054418e16"},{"sourceProfile",profile},
        {"configSHA256",m.configSHA},{"indexSHA256",c.indexHash},{"shard02HeaderSHA256",m.headerSHA},{"layer",layer},{"expert",expert},
        {"roles",records},{"descriptorCount",verified},{"indexOnlyCount",records.size()-verified},{"knownExpertStorageBytes",ownKnown==6?QJsonValue(QString::number(expertBytes)):QJsonValue(QJsonValue::Null)},
        {"wholeDonorShardVerified",false},{"donorTensorPayloadRead",false},{"checkpointWritten",false},{"comparison",comparison},{"blockers",blockers},
        {"scope","Source config, exact index and one pinned shard-02 header. Other shards: names only. Reference, when supplied, is a separately verified .moex, not permission to translate or edit."}};
}
