// Explicitly swap expert coordinates and the corresponding unquantized
// softmax-router rows. No unrelated basis mapping, no inferred routing data.
#include "router-audition.inc"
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
        require(m.format=="SafeTensors"&&m.fileBytes<=MaxPortable,"Reindex requires a single bound SafeTensors file up to 4 GiB");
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
