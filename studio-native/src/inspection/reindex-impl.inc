// Explicitly swap expert coordinates and the corresponding unquantized
// softmax-router rows. No unrelated basis mapping, no inferred routing data.
#include "../engines/routing/router-audition.inc"
QJsonObject ReindexPlan::json()const{
    QJsonObject data{{"schema","weightlab.router-reindex/1"},{"sourceSHA256",sourceSha},{"layer",layer},{"slotA",a},{"slotB",b},
        {"reviewSHA256",review},{"edits",edits},{"plannedBytes",double(planned)},{"protectedBytes",double(protectedBytes)},
        {"router","swap raw rows A/B in the bound routed-expert gate matrix"},{"expertWeights","swap every bound projection/sidecar at the same slots"},
        {"tiePolicy","Ties at the top-k boundary may select different experts if a runtime breaks ties by slot ID."},
        {"training",false},{"wholeModelQuality","unvalidated"},{"outputSHA256",outputSha}};
    if(routerOnly){data["schema"]="weightlab.router-redirect/1";data["expertWeights"]="all expert weights and sidecars stay byte-identical";data["diagnostics"]=audition;data["scope"]="Intentional routing policy change, not coordinate relabeling. Fixed mathematical probes using binary64 dot products, high-score top-k, lower slot wins exact ties, selected softmax renormalization. These are not observed token routes or an estimated usage rate.";}
    if(sharded){
        data["sharded"]=true;
        if(!shardReceipts.isEmpty()){
            data["shards"]=shardReceipts;
            data["untouchedShardPolicy"]=copyUntouchedShards?"independent-copy":"hard-link-or-copy";
            bool anyHardLinked=false;
            for(const auto&v:shardReceipts)if(v.toObject()["hardLinked"].toBool())anyHardLinked=true;
            if(anyHardLinked){
                data["hardLinkNotice"]="One or more untouched shards are hard-linked to the source checkpoint; external in-place edits to linked output shards will mutate the source files. Re-stage with copyUntouchedShards=true if independent output files are required.";
            }
        }
    }
    return data;
}
ReindexPlan reindexSlots(const QString&path,const Binding&binding,int a,int b,const QString&destination,
                          const QString&expected,const Progress&pg,bool routerOnly,bool copyUntouchedShards){
    const QString shardedIndex=resolveShardedIndexPath(path);
    const bool isSharded=!shardedIndex.isEmpty();
    if(!destination.isEmpty()){
        if(isSharded){(void)resolveShardedDestination(destination,shardedIndex);}
        else{QFileInfo d(destination);require(destination.endsWith(".safetensors",Qt::CaseInsensitive)&&!d.exists()&&!d.isSymLink(),"Choose a new SafeTensors output; no overwrite");}
    }
    require(a>=0&&b>=0&&a<binding.count&&b<binding.count&&a!=b,"Select two different valid expert slots");
    QFile src;
    Model m;
    U64 totalBytes=0;
    if(isSharded){
        m=readShardedModel(shardedIndex,pg);
        require(!m.readOnlySourceShard&&binding.source["profile"]!=ArchiveOnlyProfile,"Router editing is disabled for export-only sources and partial checkpoints");
        require(m.headerHash==binding.sha,"Target sharded index SHA-256 does not match trusted binding");
        for(const auto&s:m.shards)totalBytes=add(totalBytes,s.bytes,"total sharded bytes");
    }else{
        src.setFileName(path);require(src.open(QIODevice::ReadOnly),readError(path));m=readModelOpen(src,path,pg);
        require(!m.readOnlySourceShard&&binding.source["profile"]!=ArchiveOnlyProfile,"Router editing is disabled for export-only sources and partial checkpoints");
        require(m.format=="SafeTensors"&&m.fileBytes<=MaxExactJson,"Reindex requires a single bound SafeTensors file within 64-bit JSON limits");
        if(destination.isEmpty())require(hashSegment(src,0,m.fileBytes,nullptr,nullptr,pg,"Checking router edit identity")==binding.sha,"Target bytes do not match trusted binding");
        totalBytes=m.fileBytes;
    }
    auto L=boundSlot(m,binding,a),R=boundSlot(m,binding,b);require(L.size()==R.size(),"Incomplete expert dependency sets");
    const QString gate=QString("model.layers.%1.mlp.gate.weight").arg(binding.layer),
                  packedGate=QString("model.layers.%1.block_sparse_moe.router.layer.weight").arg(binding.layer),
                  bsmGate=QString("model.layers.%1.block_sparse_moe.gate.weight").arg(binding.layer);
    const Tensor*rt=nullptr;
    for(const auto&t:m.tensors)if(t.name==gate||t.name==packedGate||t.name==bsmGate){require(!rt,"Multiple candidate router matrices; refusing ambiguity");rt=&t;}
    require(rt&&rt->shape==QVector<U64>{U64(binding.count),U64(binding.hidden)},"Router has unexpected slot/hidden axes");
    const U64 row=U64(binding.hidden)*safeType(rt->dtype).unit;
    require(row*binding.count==rt->bytes,"Router row bytes disagree with shape");
    QJsonArray audition;
    if(routerOnly){
        L.clear();R.clear();
        if(isSharded){
            require(rt->shard>=0&&rt->shard<m.shards.size(),"Router shard invalid");
            QFile rf(m.shards[rt->shard].path);require(rf.open(QIODevice::ReadOnly),readError(m.shards[rt->shard].path));
            audition=fixedRouterAudition(rf,*rt,binding,a,b,pg);
        }else{
            audition=fixedRouterAudition(src,*rt,binding,a,b,pg);
        }
    }
    const QString rtShardName=rt->shard>=0?m.shards[rt->shard].name:QString();
    L<<Spec{"router.weight",rt->dtype,{U64(binding.hidden)},row,rt->offset+U64(a)*row,{},rt->name,rt->shard,rtShardName};
    R<<Spec{"router.weight",rt->dtype,{U64(binding.hidden)},row,rt->offset+U64(b)*row,{},rt->name,rt->shard,rtShardName};
    auto hashSlotSpec=[&](const Spec&sp,const QString&phase)->QString{
        if(isSharded){
            require(sp.shard>=0&&sp.shard<m.shards.size(),"Invalid slot shard index");
            QFile sf(m.shards[sp.shard].path);require(sf.open(QIODevice::ReadOnly),readError(m.shards[sp.shard].path));
            return hashSegment(sf,sp.offset,sp.size,&sp,nullptr,pg,phase);
        }
        return hashSegment(src,sp.offset,sp.size,&sp,nullptr,pg,phase);
    };
    struct Swap{Spec source,target;int from,to;QString before,after;};QVector<Swap> swaps;
    for(int j=0;j<L.size();++j){
        require(L[j].role==R[j].role&&L[j].size==R[j].size&&L[j].dtype==R[j].dtype&&L[j].shape==R[j].shape,"Swapped slots differ in geometry");
        auto x=hashSlotSpec(L[j],"Reading first routed slot"),
             y=hashSlotSpec(R[j],"Reading second routed slot");
        swaps<<Swap{R[j],L[j],b,a,x,y}<<Swap{L[j],R[j],a,b,y,x};
    }
    std::sort(swaps.begin(),swaps.end(),[](const Swap&x,const Swap&y){return x.target.shard!=y.target.shard?x.target.shard<y.target.shard:x.target.offset<y.target.offset;});
    ReindexPlan p;p.routerOnly=routerOnly;p.sharded=isSharded;p.copyUntouchedShards=copyUntouchedShards;p.audition=audition;p.sourceSha=binding.sha;p.layer=binding.layer;p.a=a;p.b=b;
    QMap<int,U64> cursors;
    for(const auto&s:swaps){const auto&d=s.target;
        const U64 limit=isSharded?m.shards[d.shard].bytes:m.fileBytes;
        const U64 cur=cursors.value(d.shard,0);
        require(d.offset>=cur&&d.size<=limit&&d.offset<=limit-d.size,"Overlapping or invalid reindex edit");
        QJsonObject editObj{{"role",d.role},{"fromSlot",s.from},{"toSlot",s.to},{"dtype",d.dtype},
            {"sourceOffset",double(s.source.offset)},{"targetOffset",double(d.offset)},{"bytes",double(d.size)},
            {"beforeSHA256",s.before},{"afterSHA256",s.after}};
        if(isSharded){editObj["sourceShard"]=s.source.shardName;editObj["targetShard"]=d.shardName;}
        p.edits.append(editObj);
        p.planned=add(p.planned,d.size,"planned reindex bytes");cursors[d.shard]=d.offset+d.size;
    }
    p.protectedBytes=totalBytes-p.planned;
    p.review=QString::fromLatin1(QCryptographicHash::hash(QJsonDocument(p.json()).toJson(QJsonDocument::Compact),QCryptographicHash::Sha256).toHex());
    if(destination.isEmpty())return p;
    require(!expected.isEmpty()&&p.review==expected,"Router plan changed; review again before staging");
    if(isSharded){
        QVector<ShardPatchEdit> patchEdits;patchEdits.reserve(swaps.size());
        for(const auto&s:swaps){
            patchEdits.append({s.target.shard,s.target.offset,s.target.size,s.target,s.after,[&,s](QIODevice*out){
                require(s.source.shard>=0&&s.source.shard<m.shards.size(),"Invalid source shard during reindex");
                QFile sf(m.shards[s.source.shard].path);require(sf.open(QIODevice::ReadOnly),readError(m.shards[s.source.shard].path));
                require(hashSegment(sf,s.source.offset,s.source.size,&s.source,out,pg,"Swapping routed slot bytes")==s.after,"Source shard changed during reindex");
            }});
        }
        const ShardedCommitResult committed=commitShardedCoW(m,destination,patchEdits,pg,copyUntouchedShards);
        p.output=committed.outputDir;p.outputSha=committed.indexSha;p.shardReceipts=committed.shardReceipts;
        return p;
    }
    require(destination.endsWith(".safetensors",Qt::CaseInsensitive)&&!QFileInfo::exists(destination),"Choose a new SafeTensors output, never an existing file");
    QTemporaryFile stage(QFileInfo(destination).absolutePath()+"/.weightlab-router-XXXXXX");require(stage.open(),"Cannot create private router stage");
    QCryptographicHash srcFullSha(QCryptographicHash::Sha256),expectedOutputSha(QCryptographicHash::Sha256);
    auto keep=[&](U64 start,U64 length){if(length)streamSegment(src,start,length,nullptr,&stage,pg,"Copying unmodified tensor bytes",&srcFullSha,&expectedOutputSha);};
    U64 cursor=0;for(const auto&s:swaps){
        keep(cursor,s.target.offset-cursor);
        require(hashSegment(src,s.target.offset,s.target.size,nullptr,nullptr,pg,"Reading replaced slot",nullptr,0,&srcFullSha)==s.before,"Source changed during reindex");
        require(hashSegment(src,s.source.offset,s.source.size,&s.source,&stage,pg,"Swapping routed slot bytes",nullptr,0,&expectedOutputSha)==s.after,"Source changed during reindex");
        cursor=s.target.offset+s.target.size;
    }
    keep(cursor,m.fileBytes-cursor);
    require(U64(src.size())==m.fileBytes&&QString::fromLatin1(srcFullSha.result().toHex())==binding.sha,"Checkpoint changed during reindex");
    const QString expectedSha=QString::fromLatin1(expectedOutputSha.result().toHex());
    require(stage.flush()&&U64(stage.size())==m.fileBytes,"Incomplete router swap output");const auto stagedPath=stage.fileName();stage.close();
    {QFile verify(stagedPath);require(verify.open(QIODevice::ReadOnly),"Cannot reopen router swap stage");
        auto parsed=readModelOpen(verify,stagedPath,pg);require(parsed.headerHash==m.headerHash&&parsed.format==m.format,"Reindexed file header changed");
        QCryptographicHash outputSha(QCryptographicHash::Sha256);
        cursor=0;
        for(const auto&s:swaps){
            if(s.target.offset>cursor)streamSegment(verify,cursor,s.target.offset-cursor,nullptr,nullptr,pg,"Verifying untouched bytes",&outputSha);
            require(hashSegment(verify,s.target.offset,s.target.size,&s.target,nullptr,pg,"Verifying router/slot readback",nullptr,0,&outputSha)==s.after,"Incorrect routed slot bytes");
            cursor=s.target.offset+s.target.size;
        }
        if(m.fileBytes>cursor)streamSegment(verify,cursor,m.fileBytes-cursor,nullptr,nullptr,pg,"Verifying untouched bytes",&outputSha);
        p.outputSha=QString::fromLatin1(outputSha.result().toHex());
        require(U64(verify.size())==m.fileBytes&&p.outputSha==expectedSha,"Unrelated tensor or header changed");}
    report(pg,"Committing reindexed checkpoint",1,1);require(!QFileInfo::exists(destination)&&stage.rename(destination),"Cannot commit a new router output without overwriting");
    stage.setAutoRemove(false);p.output=destination;return p;
}
QJsonObject RouterRowStagePlan::json()const{
    QJsonObject receipt{
        {"schema","weightlab.router-calibration-receipt/1"},
        {"status","calibrated"},
        {"routerUpdated",true},
        {"sourceSHA256",sourceSha},
        {"layerIndex",layer},
        {"targetExpertIndex",slot},
        {"activationProvenance",activationProvenance},
        {"ridgeLambda",ridgeLambda},
        {"preTopKOccupancy",preTopKOccupancy>=0?QJsonValue(preTopKOccupancy):QJsonValue(QJsonValue::Null)},
        {"postTopKOccupancy",postTopKOccupancy>=0?QJsonValue(postTopKOccupancy):QJsonValue(QJsonValue::Null)},
        {"preMeanSoftmaxMass",preMeanSoftmaxMass>=0?QJsonValue(preMeanSoftmaxMass):QJsonValue(QJsonValue::Null)},
        {"postMeanSoftmaxMass",postMeanSoftmaxMass>=0?QJsonValue(postMeanSoftmaxMass):QJsonValue(QJsonValue::Null)},
        {"beforeRowSHA256",beforeRowSha},
        {"afterRowSHA256",afterRowSha}
    };
    return {{"schema","weightlab.router-row-stage/1"},{"sourceSHA256",sourceSha},{"layer",layer},{"slot",slot},
        {"tensor",tensorName},{"dtype",dtype},{"hidden",hidden},{"targetOffset",double(targetOffset)},
        {"rowBytes",double(rowBytes)},{"protectedBytes",double(protectedBytes)},
        {"beforeRowSHA256",beforeRowSha},{"afterRowSHA256",afterRowSha},{"reviewSHA256",review},
        {"calibrationReceipt",receipt},{"router","write calibrated row directly into native router weight tensor"},
        {"expertWeights","all expert weights and sidecars stay byte-identical"},{"training",false},
        {"outputSHA256",outputSha}};
}
RouterRowStagePlan stageCalibratedRouterRow(const QString&path,const Binding&binding,int slot,const QByteArray&calibratedRowBytes,
                                            const QJsonObject&calibrationReceipt,const QString&destination,
                                            const QString&expected,const Progress&pg){
    if(!destination.isEmpty()){QFileInfo d(destination);require(destination.endsWith(".safetensors",Qt::CaseInsensitive)&&!d.exists()&&!d.isSymLink(),"Choose a new SafeTensors output; no overwrite");}
    require(slot>=0&&slot<binding.count,"Select a valid expert slot");
    require(!calibrationReceipt.isEmpty(),"Calibrated router staging requires a bound calibration receipt");
    require(calibrationReceipt.value("schema").toString()=="weightlab.router-calibration-receipt/1",
            "Calibration receipt schema must be weightlab.router-calibration-receipt/1");
    require(calibrationReceipt.value("status").toString()=="calibrated",
            "Calibration receipt status must be calibrated");
    require(calibrationReceipt.value("routerUpdated").isBool()&&calibrationReceipt.value("routerUpdated").toBool(),
            "Calibration receipt must confirm routerUpdated=true");
    QFile src(path);require(src.open(QIODevice::ReadOnly),readError(path));auto m=readModelOpen(src,path,pg);
    require(!m.readOnlySourceShard&&binding.source["profile"]!=ArchiveOnlyProfile,"Router editing is disabled for export-only sources and partial checkpoints");
    require(m.format=="SafeTensors"&&m.fileBytes<=MaxExactJson,"Router staging requires a single bound SafeTensors file within 64-bit JSON limits");
    if(destination.isEmpty())require(hashSegment(src,0,m.fileBytes,nullptr,nullptr,pg,"Checking router staging identity")==binding.sha,"Target bytes do not match trusted binding");
    // Validate bound slot topology against checkpoint before locating router.
    (void)boundSlot(m,binding,slot);
    const QString gate=QString("model.layers.%1.mlp.gate.weight").arg(binding.layer);
    const QString packedGate=QString("model.layers.%1.block_sparse_moe.router.layer.weight").arg(binding.layer);
    const Tensor*rt=nullptr;
    for(const auto&t:m.tensors)if(t.name==gate||t.name==packedGate){require(!rt,"Multiple candidate router matrices; refusing ambiguity");rt=&t;}
    require(rt&&rt->shape==QVector<U64>{U64(binding.count),U64(binding.hidden)},"Router has unexpected slot/hidden axes");
    require(QStringList{"F32","F16","BF16"}.contains(rt->dtype),"Unsupported native router dtype: "+rt->dtype);
    const int unit=safeType(rt->dtype).unit;
    const U64 rowBytes=U64(binding.hidden)*U64(unit);
    require(rowBytes*U64(binding.count)==rt->bytes,"Router row bytes disagree with shape");
    require(U64(calibratedRowBytes.size())==rowBytes,"Calibrated router row byte length disagrees with target router geometry/dtype");
    for(int j=0;j<binding.hidden;++j){
        const double v=decode(reinterpret_cast<const uchar*>(calibratedRowBytes.constData()+j*unit),rt->dtype);
        require(std::isfinite(v),"Calibrated router row contains non-finite value");
    }
    const U64 targetOffset=rt->offset+U64(slot)*rowBytes;
    require(targetOffset<=m.fileBytes&&rowBytes<=m.fileBytes-targetOffset,"Calibrated router row offset outside file");
    const Spec rowSpec{"router.weight",rt->dtype,{U64(binding.hidden)},rowBytes,targetOffset,{}};
    const QString beforeSha=hashSegment(src,targetOffset,rowBytes,&rowSpec,nullptr,pg,"Reading target router row");
    const QString afterSha=digest(calibratedRowBytes);

    auto readBoundString=[&](const QString&primary,const QString&alias,const QString&err)->QString{
        const bool hasPrimary=calibrationReceipt.contains(primary);
        const bool hasAlias=!alias.isEmpty()&&calibrationReceipt.contains(alias);
        require(hasPrimary||hasAlias,err);
        QString val;
        if(hasPrimary){require(calibrationReceipt.value(primary).isString(),err);val=calibrationReceipt.value(primary).toString();}
        if(hasAlias){
            require(calibrationReceipt.value(alias).isString(),err);
            const QString aliasVal=calibrationReceipt.value(alias).toString();
            if(hasPrimary)require(val==aliasVal,err);
            else val=aliasVal;
        }
        require(!val.isEmpty(),err);
        return val;
    };
    auto requireExactInt=[&](const QString&key,int expectedVal,const QString&err){
        require(calibrationReceipt.contains(key)&&calibrationReceipt.value(key).isDouble(),err);
        const double rawVal=calibrationReceipt.value(key).toDouble(-1);
        require(std::isfinite(rawVal)&&std::floor(rawVal)==rawVal&&rawVal==double(expectedVal),err);
    };
    require(readBoundString("sourceSHA256","sourceSha256","Calibration receipt must bind sourceSHA256")==binding.sha,
            "Calibration receipt sourceSHA256 does not match target checkpoint");
    requireExactInt("layerIndex",binding.layer,"Calibration receipt layerIndex does not match target layer");
    requireExactInt("targetExpertIndex",slot,"Calibration receipt targetExpertIndex does not match target slot");
    require(readBoundString("beforeRowSha256","beforeRowSHA256","Calibration receipt must bind beforeRowSha256")==beforeSha,
            "Calibration receipt beforeRowSha256 does not match target router row");
    require(readBoundString("afterRowSha256","afterRowSHA256","Calibration receipt must bind afterRowSha256")==afterSha,
            "Calibration receipt afterRowSha256 does not match calibrated router row bytes");
    require(calibrationReceipt.value("activationProvenance").isString(),"Calibration receipt must record activationProvenance");
    const QString provenance=calibrationReceipt.value("activationProvenance").toString().trimmed();
    require(!provenance.isEmpty()&&provenance!="none"&&provenance!="unrecorded",
            "Calibration receipt must record authentic activationProvenance");
    require(calibrationReceipt.value("ridgeLambda").isDouble(),"Calibration receipt must record positive ridgeLambda");
    const double lam=calibrationReceipt.value("ridgeLambda").toDouble(0);
    require(std::isfinite(lam)&&lam>0,"Calibration receipt ridgeLambda must be finite and positive");
    if(calibrationReceipt.contains("routerTensorName")&&!calibrationReceipt.value("routerTensorName").isNull()){
        require(calibrationReceipt.value("routerTensorName").isString()&&calibrationReceipt.value("routerTensorName").toString()==rt->name,
                "Calibration receipt routerTensorName does not match target router tensor");
    }
    if(calibrationReceipt.contains("routerDtype")&&!calibrationReceipt.value("routerDtype").isNull()){
        require(calibrationReceipt.value("routerDtype").isString()&&calibrationReceipt.value("routerDtype").toString()==rt->dtype,
                "Calibration receipt routerDtype does not match target router dtype");
    }
    if(calibrationReceipt.contains("hiddenDim")&&!calibrationReceipt.value("hiddenDim").isNull()){
        requireExactInt("hiddenDim",binding.hidden,"Calibration receipt hiddenDim does not match target router hidden dimension");
    }
    if(calibrationReceipt.contains("sampleCount")&&!calibrationReceipt.value("sampleCount").isNull()){
        require(calibrationReceipt.value("sampleCount").isDouble(),"Calibration receipt sampleCount must be a positive integer");
        const double sc=calibrationReceipt.value("sampleCount").toDouble(0);
        require(std::isfinite(sc)&&std::floor(sc)==sc&&sc>=1,"Calibration receipt sampleCount must be a positive integer");
    }

    RouterRowStagePlan p;
    p.sourceSha=binding.sha;p.layer=binding.layer;p.slot=slot;p.hidden=binding.hidden;
    p.tensorName=rt->name;p.dtype=rt->dtype;p.targetOffset=targetOffset;p.rowBytes=rowBytes;
    p.protectedBytes=m.fileBytes-rowBytes;p.beforeRowSha=beforeSha;p.afterRowSha=afterSha;
    p.activationProvenance=provenance;p.ridgeLambda=lam;
    const auto optRate=[&](const QString&k,double&dst){
        if(calibrationReceipt.contains(k)&&!calibrationReceipt.value(k).isNull()){
            require(calibrationReceipt.value(k).isDouble(),"Calibration receipt metric "+k+" must be a finite rate in [0,1]");
            const double v=calibrationReceipt.value(k).toDouble(-1);
            require(std::isfinite(v)&&v>=0&&v<=1,"Calibration receipt metric "+k+" must be a finite rate in [0,1]");
            dst=v;
        }
    };
    optRate("preTopKOccupancy",p.preTopKOccupancy);
    optRate("postTopKOccupancy",p.postTopKOccupancy);
    optRate("preMeanSoftmaxMass",p.preMeanSoftmaxMass);
    optRate("postMeanSoftmaxMass",p.postMeanSoftmaxMass);
    p.review=QString::fromLatin1(QCryptographicHash::hash(QJsonDocument(p.json()).toJson(QJsonDocument::Compact),QCryptographicHash::Sha256).toHex());
    if(destination.isEmpty())return p;
    require(!expected.isEmpty()&&p.review==expected,"Router calibration plan changed; review again before staging");
    require(destination.endsWith(".safetensors",Qt::CaseInsensitive)&&!QFileInfo::exists(destination),"Choose a new SafeTensors output, never an existing file");
    QTemporaryFile stage(QFileInfo(destination).absolutePath()+"/.weightlab-router-row-XXXXXX");
    require(stage.open(),"Cannot create private router row stage");
    QCryptographicHash srcFullSha(QCryptographicHash::Sha256),expectedOutputSha(QCryptographicHash::Sha256);
    auto keep=[&](U64 start,U64 length){if(length)streamSegment(src,start,length,nullptr,&stage,pg,"Copying unmodified tensor bytes",&srcFullSha,&expectedOutputSha);};
    keep(0,targetOffset);
    require(hashSegment(src,targetOffset,rowBytes,nullptr,nullptr,pg,"Reading replaced router row",nullptr,0,&srcFullSha)==beforeSha,"Source changed during router row staging");
    require(stage.write(calibratedRowBytes)==calibratedRowBytes.size(),"Cannot write calibrated router row bytes");
    noteWrite(U64(calibratedRowBytes.size()));
    expectedOutputSha.addData(calibratedRowBytes);
    noteSha(U64(calibratedRowBytes.size()));
    keep(targetOffset+rowBytes,m.fileBytes-(targetOffset+rowBytes));
    require(U64(src.size())==m.fileBytes&&QString::fromLatin1(srcFullSha.result().toHex())==binding.sha,"Checkpoint changed during router row staging");
    const QString expectedSha=QString::fromLatin1(expectedOutputSha.result().toHex());
    require(stage.flush()&&U64(stage.size())==m.fileBytes,"Incomplete router row stage output");
    const auto stagedPath=stage.fileName();stage.close();
    {
        QFile verify(stagedPath);require(verify.open(QIODevice::ReadOnly),"Cannot reopen calibrated router stage");
        auto parsed=readModelOpen(verify,stagedPath,pg);
        require(parsed.headerHash==m.headerHash&&parsed.format==m.format,"Staged router file header changed");
        QCryptographicHash outputSha(QCryptographicHash::Sha256);
        if(targetOffset>0)streamSegment(verify,0,targetOffset,nullptr,nullptr,pg,"Verifying untouched bytes",&outputSha);
        require(hashSegment(verify,targetOffset,rowBytes,&rowSpec,nullptr,pg,"Verifying calibrated router row readback",nullptr,0,&outputSha)==afterSha,
                "Incorrect calibrated router row bytes");
        if(m.fileBytes>targetOffset+rowBytes)streamSegment(verify,targetOffset+rowBytes,m.fileBytes-(targetOffset+rowBytes),nullptr,nullptr,pg,"Verifying untouched bytes",&outputSha);
        p.outputSha=QString::fromLatin1(outputSha.result().toHex());
        require(U64(verify.size())==m.fileBytes&&p.outputSha==expectedSha,"Unrelated tensor or header changed");
    }
    report(pg,"Committing calibrated router checkpoint",1,1);
    require(!QFileInfo::exists(destination)&&stage.rename(destination),"Cannot commit a new router output without overwriting");
    stage.setAutoRemove(false);p.output=destination;return p;
}
