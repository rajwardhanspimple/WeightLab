// Explicitly swap expert coordinates and the corresponding unquantized
// softmax-router rows. No unrelated basis mapping, no inferred routing data.
#include "router-audition.inc"
QJsonObject ReindexPlan::json()const{
    QJsonObject data{{"schema","weightlab.router-reindex/1"},{"sourceSHA256",sourceSha},{"layer",layer},{"slotA",a},{"slotB",b},
        {"reviewSHA256",review},{"edits",edits},{"plannedBytes",double(planned)},{"protectedBytes",double(protectedBytes)},
        {"router","swap raw rows A/B in the bound routed-expert gate matrix"},{"expertWeights","swap every bound projection/sidecar at the same slots"},
        {"tiePolicy","Ties at the top-k boundary may select different experts if a runtime breaks ties by slot ID."},
        {"training",false},{"wholeModelQuality","unvalidated"},{"outputSHA256",outputSha}};
    if(routerOnly){data["schema"]="weightlab.router-redirect/1";data["expertWeights"]="all expert weights and sidecars stay byte-identical";data["diagnostics"]=audition;data["scope"]="Intentional routing policy change, not coordinate relabeling. Fixed mathematical probes using binary64 dot products, high-score top-k, lower slot wins exact ties, selected softmax renormalization. These are not observed token routes or an estimated usage rate.";}return data;
}
ReindexPlan reindexSlots(const QString&path,const Binding&binding,int a,int b,const QString&destination,
                          const QString&expected,const Progress&pg,bool routerOnly){
    if(!destination.isEmpty()){QFileInfo d(destination);require(destination.endsWith(".safetensors",Qt::CaseInsensitive)&&!d.exists()&&!d.isSymLink(),"Choose a new SafeTensors output; no overwrite");}
    require(a>=0&&b>=0&&a<binding.count&&b<binding.count&&a!=b,"Select two different valid expert slots");
    QFile src(path);require(src.open(QIODevice::ReadOnly),readError(path));auto m=readModelOpen(src,path,pg);
    require(!m.readOnlySourceShard&&binding.source["profile"]!=ArchiveOnlyProfile,"Router editing is disabled for export-only sources and partial checkpoints");
    require(m.format=="SafeTensors"&&m.fileBytes<=MaxPortable,"Reindex requires a single bound SafeTensors file up to 4 GiB");
    require(hashSegment(src,0,m.fileBytes,nullptr,nullptr,pg,"Checking router edit identity")==binding.sha,"Target bytes do not match trusted binding");
    auto L=boundSlot(m,binding,a),R=boundSlot(m,binding,b);require(L.size()==R.size(),"Incomplete expert dependency sets");
    const QString gate=QString("model.layers.%1.mlp.gate.weight").arg(binding.layer),packedGate=QString("model.layers.%1.block_sparse_moe.router.layer.weight").arg(binding.layer);const Tensor*rt=nullptr;
    for(const auto&t:m.tensors)if(t.name==gate||t.name==packedGate){require(!rt,"Multiple candidate router matrices; refusing ambiguity");rt=&t;}
    require(rt&&rt->shape==QVector<U64>{U64(binding.count),U64(binding.hidden)},"Router has unexpected slot/hidden axes");
    const U64 row=U64(binding.hidden)*safeType(rt->dtype).unit;
    require(row*binding.count==rt->bytes,"Router row bytes disagree with shape");
    QJsonArray audition;if(routerOnly){L.clear();R.clear();audition=fixedRouterAudition(src,*rt,binding,a,b,pg);}
    L<<Spec{"router.weight",rt->dtype,{U64(binding.hidden)},row,rt->offset+U64(a)*row,{}};
    R<<Spec{"router.weight",rt->dtype,{U64(binding.hidden)},row,rt->offset+U64(b)*row,{}};
    struct Swap{Spec source,target;int from,to;QString before,after;};QVector<Swap> swaps;
    for(int j=0;j<L.size();++j){
        require(L[j].role==R[j].role&&L[j].size==R[j].size&&L[j].dtype==R[j].dtype&&L[j].shape==R[j].shape,"Swapped slots differ in geometry");
        auto x=hashSegment(src,L[j].offset,L[j].size,&L[j],nullptr,pg,"Reading first routed slot"),
             y=hashSegment(src,R[j].offset,R[j].size,&R[j],nullptr,pg,"Reading second routed slot");
        swaps<<Swap{R[j],L[j],b,a,x,y}<<Swap{L[j],R[j],a,b,y,x};
    }
    std::sort(swaps.begin(),swaps.end(),[](const Swap&x,const Swap&y){return x.target.offset<y.target.offset;});
    ReindexPlan p;p.routerOnly=routerOnly;p.audition=audition;p.sourceSha=binding.sha;p.layer=binding.layer;p.a=a;p.b=b;U64 cursor=0;
    for(const auto&s:swaps){const auto&d=s.target;
        require(d.offset>=cursor&&d.offset+d.size<=m.fileBytes,"Overlapping or invalid reindex edit");
        p.edits.append(QJsonObject{{"role",d.role},{"fromSlot",s.from},{"toSlot",s.to},{"dtype",d.dtype},
            {"sourceOffset",double(s.source.offset)},{"targetOffset",double(d.offset)},{"bytes",double(d.size)},
            {"beforeSHA256",s.before},{"afterSHA256",s.after}});
        p.planned+=d.size;cursor=d.offset+d.size;
    }
    p.protectedBytes=m.fileBytes-p.planned;
    p.review=QString::fromLatin1(QCryptographicHash::hash(QJsonDocument(p.json()).toJson(QJsonDocument::Compact),QCryptographicHash::Sha256).toHex());
    if(destination.isEmpty())return p;
    require(!expected.isEmpty()&&p.review==expected,"Router plan changed; review again before staging");
    require(destination.endsWith(".safetensors",Qt::CaseInsensitive)&&!QFileInfo::exists(destination),"Choose a new SafeTensors output, never an existing file");
    QTemporaryFile stage(QFileInfo(destination).absolutePath()+"/.weightlab-router-XXXXXX");require(stage.open(),"Cannot create private router stage");
    struct Gap{U64 pos,len;QString digest;};QVector<Gap> gaps;
    auto keep=[&](U64 start,U64 length){if(length)gaps<<Gap{start,length,hashSegment(src,start,length,nullptr,&stage,pg,"Copying unmodified tensor bytes")};};
    cursor=0;for(const auto&s:swaps){
        keep(cursor,s.target.offset-cursor);
        require(hashSegment(src,s.source.offset,s.source.size,&s.source,&stage,pg,"Swapping routed slot bytes")==s.after,"Source changed during reindex");
        cursor=s.target.offset+s.target.size;
    }
    keep(cursor,m.fileBytes-cursor);
    require(U64(src.size())==m.fileBytes&&hashSegment(src,0,m.fileBytes,nullptr,nullptr,pg,"Rechecking original checkpoint")==binding.sha,"Checkpoint changed during reindex");
    require(stage.flush()&&U64(stage.size())==m.fileBytes,"Incomplete router swap output");const auto stagedPath=stage.fileName();stage.close();
    {QFile verify(stagedPath);require(verify.open(QIODevice::ReadOnly),"Cannot reopen router swap stage");
        auto parsed=readModelOpen(verify,stagedPath,pg);require(parsed.headerHash==m.headerHash&&parsed.format==m.format,"Reindexed file header changed");
        for(const auto&g:gaps)require(hashSegment(verify,g.pos,g.len,nullptr,nullptr,pg,"Verifying untouched bytes")==g.digest&&
            hashSegment(src,g.pos,g.len,nullptr,nullptr,pg,"Comparing original untouched bytes")==g.digest,"Unrelated tensor or header changed");
        for(const auto&s:swaps)require(hashSegment(verify,s.target.offset,s.target.size,&s.target,nullptr,pg,"Verifying router/slot readback")==s.after,"Incorrect routed slot bytes");
        p.outputSha=hashSegment(verify,0,m.fileBytes,nullptr,nullptr,pg,"Hashing reindexed output");}
    report(pg,"Committing reindexed checkpoint",1,1);require(!QFileInfo::exists(destination)&&stage.rename(destination),"Cannot commit a new router output without overwriting");
    stage.setAutoRemove(false);p.output=destination;return p;
}
QJsonObject RouterRowStagePlan::json()const{
    QJsonObject receipt{
        {"activationProvenance",activationProvenance.isEmpty()?QStringLiteral("unrecorded"):activationProvenance},
        {"ridgeLambda",ridgeLambda>0?QJsonValue(ridgeLambda):QJsonValue(QJsonValue::Null)},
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
                                            const QString&destination,const QString&expected,const Progress&pg,
                                            const QJsonObject&calibrationReceipt){
    if(!destination.isEmpty()){QFileInfo d(destination);require(destination.endsWith(".safetensors",Qt::CaseInsensitive)&&!d.exists()&&!d.isSymLink(),"Choose a new SafeTensors output; no overwrite");}
    require(slot>=0&&slot<binding.count,"Select a valid expert slot");
    QFile src(path);require(src.open(QIODevice::ReadOnly),readError(path));auto m=readModelOpen(src,path,pg);
    require(!m.readOnlySourceShard&&binding.source["profile"]!=ArchiveOnlyProfile,"Router editing is disabled for export-only sources and partial checkpoints");
    require(m.format=="SafeTensors"&&m.fileBytes<=MaxPortable,"Router staging requires a single bound SafeTensors file up to 4 GiB");
    require(hashSegment(src,0,m.fileBytes,nullptr,nullptr,pg,"Checking router staging identity")==binding.sha,"Target bytes do not match trusted binding");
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

    RouterRowStagePlan p;
    p.sourceSha=binding.sha;p.layer=binding.layer;p.slot=slot;p.hidden=binding.hidden;
    p.tensorName=rt->name;p.dtype=rt->dtype;p.targetOffset=targetOffset;p.rowBytes=rowBytes;
    p.protectedBytes=m.fileBytes-rowBytes;p.beforeRowSha=beforeSha;p.afterRowSha=afterSha;
    if(!calibrationReceipt.isEmpty()){
        p.activationProvenance=calibrationReceipt.value("activationProvenance").toString();
        const double lam=calibrationReceipt.value("ridgeLambda").toDouble(0);
        if(std::isfinite(lam)&&lam>0)p.ridgeLambda=lam;
        const auto optRate=[&](const QString&k,double&dst){
            if(calibrationReceipt.contains(k)&&calibrationReceipt.value(k).isDouble()){
                const double v=calibrationReceipt.value(k).toDouble(-1);
                if(std::isfinite(v)&&v>=0&&v<=1)dst=v;
            }
        };
        optRate("preTopKOccupancy",p.preTopKOccupancy);
        optRate("postTopKOccupancy",p.postTopKOccupancy);
        optRate("preMeanSoftmaxMass",p.preMeanSoftmaxMass);
        optRate("postMeanSoftmaxMass",p.postMeanSoftmaxMass);
    }
    p.review=QString::fromLatin1(QCryptographicHash::hash(QJsonDocument(p.json()).toJson(QJsonDocument::Compact),QCryptographicHash::Sha256).toHex());
    if(destination.isEmpty())return p;
    require(!expected.isEmpty()&&p.review==expected,"Router calibration plan changed; review again before staging");
    require(destination.endsWith(".safetensors",Qt::CaseInsensitive)&&!QFileInfo::exists(destination),"Choose a new SafeTensors output, never an existing file");
    QTemporaryFile stage(QFileInfo(destination).absolutePath()+"/.weightlab-router-row-XXXXXX");
    require(stage.open(),"Cannot create private router row stage");
    struct Gap{U64 pos,len;QString digest;};QVector<Gap> gaps;
    auto keep=[&](U64 start,U64 length){if(length)gaps<<Gap{start,length,hashSegment(src,start,length,nullptr,&stage,pg,"Copying unmodified tensor bytes")};};
    keep(0,targetOffset);
    require(stage.write(calibratedRowBytes)==calibratedRowBytes.size(),"Cannot write calibrated router row bytes");
    keep(targetOffset+rowBytes,m.fileBytes-(targetOffset+rowBytes));
    require(U64(src.size())==m.fileBytes&&hashSegment(src,0,m.fileBytes,nullptr,nullptr,pg,"Rechecking original checkpoint")==binding.sha,"Checkpoint changed during router row staging");
    require(stage.flush()&&U64(stage.size())==m.fileBytes,"Incomplete router row stage output");
    const auto stagedPath=stage.fileName();stage.close();
    {
        QFile verify(stagedPath);require(verify.open(QIODevice::ReadOnly),"Cannot reopen calibrated router stage");
        auto parsed=readModelOpen(verify,stagedPath,pg);
        require(parsed.headerHash==m.headerHash&&parsed.format==m.format,"Staged router file header changed");
        for(const auto&g:gaps){
            require(hashSegment(verify,g.pos,g.len,nullptr,nullptr,pg,"Verifying untouched bytes")==g.digest&&
                    hashSegment(src,g.pos,g.len,nullptr,nullptr,pg,"Comparing original untouched bytes")==g.digest,
                    "Unrelated tensor or header changed");
        }
        require(hashSegment(verify,targetOffset,rowBytes,&rowSpec,nullptr,pg,"Verifying calibrated router row readback")==afterSha,
                "Incorrect calibrated router row bytes");
        p.outputSha=hashSegment(verify,0,m.fileBytes,nullptr,nullptr,pg,"Hashing staged router checkpoint");
    }
    report(pg,"Committing calibrated router checkpoint",1,1);
    require(!QFileInfo::exists(destination)&&stage.rename(destination),"Cannot commit a new router output without overwriting");
    stage.setAutoRemove(false);p.output=destination;return p;
}
