#include "float-transfer.inc"
#include "neutral-width.inc"
QJsonObject inspectExactWidth(const QString&path,int requested,const Progress&pg){
    QFile f(path);require(f.open(QIODevice::ReadOnly),readError(path));auto m=readModelOpen(f,path,pg);require(m.verifiedArchive&&!m.stale,"A verified .moex v2 expert archive is required");
    auto src=parseBinding(m.archiveManifest["source"].toObject());require(src.precision!="NVFP4","Exact pair folding does not support packed quantization or scale sidecars");require(requested>=1&&requested<src.intermediate,"Choose a strictly smaller positive intermediate width");
    auto dst=src;dst.intermediate=requested;const auto plan=neutralWidthPlan(f,m,src,dst,pg);QJsonArray keep;for(int i:plan.map)keep<<i;
    QJsonObject result{{"schema","weightlab.exact-width-assessment/1"},{"archiveManifestSHA256",m.manifestHash},{"sourcePrecision",src.precision},{"hiddenWidth",src.hidden},{"sourceWidth",src.intermediate},
        {"requestedWidth",requested},{"planFound",plan.error.isEmpty()},{"reason",plan.error.isEmpty()?"Exact real-arithmetic mapping found for this archive.":plan.error},
        {"inertChannelsAvailable",plan.inertFound<0?QJsonValue(QJsonValue::Null):QJsonValue(plan.inertFound)},{"remainingRemovals",plan.error.isEmpty()?QJsonValue(0):plan.needed<0?QJsonValue(QJsonValue::Null):QJsonValue(plan.needed)},{"destToSource",keep},{"omittedInert",plan.omitted},{"foldedPairs",plan.folds},
        {"targetVerified",false},{"canStage",false},{"scope","Read-only archive assessment. Only proven inert channels or deterministic disjoint duplicates with corresponding gate/up rows byte-identical and down-column sums exactly representable qualify. Not exhaustive; hidden basis unchanged. Real-arithmetic equivalence does not guarantee bitwise runtime accumulation. Staging requires a separate, verified same-lineage target witness."}};
    if(src.source["profile"]==ArchiveOnlyProfile){result["exportOnlyProfile"]=true;result["scope"]="Isolated read-only contraction assessment. This source profile never allows target staging, even if an exact map was found."; }return result;
}
// Included by core.cpp to share its single graph validator and checked streaming I/O.
QJsonObject TransferPlan::json()const {
    QJsonArray rangeArray;
    for(const auto&r:ranges)rangeArray.append(QJsonObject{{"role",r.role},{"dtype",r.dtype},
        {"start",double(r.offset)},{"endExclusive",double(r.offset+r.length)},
        {"beforeSHA256",r.before},{"afterSHA256",r.after},{"changesBytes",r.before!=r.after}});
    return {{"schema","weightlab.native-transfer/1"},{"decision",verdict},{"allowed",allowed},
        {"reason",reason},{"sourceCheckpoint",sourceSha},{"sourceSlot",from},{"targetCheckpoint",targetSha},
        {"targetSlot",to},{"archiveManifestSHA256",manifest},{"differences",QJsonArray::fromStringList(differences)},
        {"conversion",QJsonObject{{"sourcePrecision",sourcePrecision},{"targetPrecision",targetPrecision},{"rounding",sourcePrecision==targetPrecision?"none":"nearest, ties to even"},{"maxAbsError",maxAbsError},{"roundedScalars",double(roundedScalars)}}},{"intermediateMapping",widthMapping},{"ranges",rangeArray},{"plannedBytes",double(plannedBytes)},{"protectedBytes",double(protectedBytes)},
        {"outputSHA256",outputSha},{"router","unchanged"},{"training",false},{"quality","unvalidated"}};
}
TransferPlan transferExpert(const QString& archivePath,const QString& targetPath,const Binding& binding,
        int slot,const QString&destination,const QString&expectedManifest,const Progress&progress){
    TransferPlan p;
    QFile archive(archivePath),target(targetPath);
    require(archive.open(QIODevice::ReadOnly),readError(archivePath));
    require(target.open(QIODevice::ReadOnly),readError(targetPath));
    auto archiveModel=readModelOpen(archive,archivePath,progress);
    require(archiveModel.format=="MOEX v2"&&archiveModel.verifiedArchive,"A verified MOEX v2 archive is required");
    p.manifest=archiveModel.manifestHash;
    require(destination.isEmpty()||!expectedManifest.isEmpty(),"Review a verified transfer plan first");
    require(expectedManifest.isEmpty()||p.manifest==expectedManifest,"Archive changed since preview; compare again");
    const auto a=parseBinding(archiveModel.archiveManifest["source"].toObject());
    const int from=archiveModel.archiveManifest["slot"].toInt(-1);
    auto m=readModelOpen(target,targetPath,progress);
    require(m.format=="SafeTensors"&&m.fileBytes<=MaxExactJson,"Only a single bound SafeTensors target within 64-bit JSON limits is supported");
    if(a.source["profile"]==ArchiveOnlyProfile||binding.source["profile"]==ArchiveOnlyProfile||m.readOnlySourceShard){p.verdict="Blocked";p.from=from;p.to=slot;p.reason="Export-only source or partial checkpoint: no target staging or router adaptation is supported. Archive verified; the target payload was not authenticated for this refused operation.";if(!destination.isEmpty())throw Error(p.reason);return p;}
    if(destination.isEmpty())require(hashSegment(target,0,m.fileBytes,nullptr,nullptr,progress,"Checking target identity")==binding.sha,
            "Target bytes do not match the trusted binding");
    p.sourcePrecision=a.precision;p.targetPrecision=binding.precision;p.sourceSha=a.sha;p.targetSha=binding.sha;p.from=from;p.to=slot;p.protectedBytes=m.fileBytes;
    auto reject=[&](const QString&reason){p.verdict="Blocked";p.reason=reason;
        if(!destination.isEmpty())throw Error(reason);
        return p;
    };
    if(slot<0||slot>=binding.count)return reject("Target expert slot does not exist.");
    const QStringList invariants{"profile","checkpoint","revision","basisSha256","layer","expertIds","topK","hidden","router"};
    for(const auto&k:invariants)if(a.source.value(k)!=binding.source.value(k))p.differences<<k;
    if(!p.differences.empty())return reject("Different basis, graph, lineage or routing: no validated no-training mapping for "+p.differences.join(", ")+".");
    const bool same=a.sha==binding.sha;
    if(same&&a.source!=binding.source)return reject("Bindings conflict for the same checkpoint digest.");
    if(!same&&m.conversionParent!=a.sha)return reject("Target has no matching declared conversion parent.");
    const bool numeric=a.precision!=binding.precision;
    if(numeric){
        p.differences<<"precision";
        const QStringList allowed{"F32","F16","BF16"};
        if(!allowed.contains(a.precision)||!allowed.contains(binding.precision))return reject("No verified conversion for quantized precision or scale sidecars.");
    }
    const bool width=a.intermediate!=binding.intermediate;WidthPlan widthPlan;
    if(width){
        p.differences<<"intermediate";
        if(numeric||a.precision=="NVFP4")return reject("Width mapping supports unchanged F32/F16/BF16 precision only; mixed precision and quantized graphs are not supported.");
        widthPlan=neutralWidthPlan(archive,archiveModel,a,binding,progress);
        if(!widthPlan.error.isEmpty())return reject(widthPlan.error);
        QJsonArray destToSource;for(int old:widthPlan.map)destToSource.append(old<0?QJsonValue(QJsonValue::Null):QJsonValue(old));
        p.widthMapping={{"sourceWidth",a.intermediate},{"targetWidth",binding.intermediate},{"destinationToSource",destToSource},
            {"omitted",widthPlan.omitted},{"padding","null = all-positive-zero channel"},{"operator","bias-free SwiGLU"},{"hiddenBasis","unchanged"}};
        if(!widthPlan.folds.isEmpty())p.widthMapping["foldedPairs"]=widthPlan.folds;
    }
    if(a.layout!=binding.layout)p.differences<<"layout";
    if(!same)p.differences<<"sha256";
    const auto dst=boundSlot(m,binding,slot),witness=boundSlot(m,binding,from);
    require(dst.size()==archiveModel.tensors.size()&&dst.size()==witness.size(),"Missing projection dependency");
    struct Edit {Spec dst;Tensor src;QString fromHash,after;};
    QVector<Edit> edits;
    auto chunks=archiveModel.archiveManifest["chunks"].toArray();
    for(int i=0;i<dst.size();++i){
        auto d=dst[i];auto t=archiveModel.tensors[i];QString after=hexHash(chunks[i].toObject()["sha256"]);
        const QString sourceDigest=after;
        require(t.name==d.role&&(width||t.shape==d.shape),"Different projection geometry: "+d.role);
        if(width){require(t.dtype==d.dtype,"Width transport precision mismatch");after=mapWidthProjection(archive,t,d,widthPlan,a.intermediate,a.hidden,sourceDigest,nullptr,progress);}
        else if(numeric){
            if(qMax(t.bytes,d.size)>32*MiB)return reject("Canonical conversion limit: 32 MiB per projection.");
            auto converted=convertProjection(archive,t,d,sourceDigest,nullptr,progress);
            if(converted.overflow)return reject("Numeric conversion overflows target precision: "+d.role+".");
            after=converted.hash;p.maxAbsError=qMax(p.maxAbsError,converted.maxError);p.roundedScalars+=converted.rounded;
        }else require(t.dtype==d.dtype&&t.bytes==d.size,"Different projection encoding: "+d.role);
        if(hashSegment(target,witness[i].offset,d.size,nullptr,nullptr,progress,"Checking original expert witness")!=after)
            return reject("Target does not reproduce archived source slot for "+d.role+"; lineage metadata alone is not proof.");
        edits.append({d,t,sourceDigest,after});
    }
    std::sort(edits.begin(),edits.end(),[](const Edit&a,const Edit&b){return a.dst.offset<b.dst.offset;});
    U64 cursor=0;
    for(const auto&e:edits){const auto&d=e.dst;require(d.offset>=cursor&&d.offset+d.size<=m.fileBytes,"Overlapping or out-of-bounds edit");
        auto before=destination.isEmpty()?hashSegment(target,d.offset,d.size,nullptr,nullptr,progress,"Reading planned target range"):QString();
        p.ranges.append({d.role,d.dtype,before,e.after,d.offset,d.size});p.plannedBytes+=d.size;cursor=d.offset+d.size;
    }
    p.protectedBytes=m.fileBytes-p.plannedBytes;p.allowed=true;p.verdict=width?(binding.intermediate<a.intermediate?(widthPlan.folds.isEmpty()?"Witnessed inert-channel contraction":"Witnessed duplicate-channel contraction"):"Witnessed neutral-channel expansion"):numeric?"Witnessed numeric conversion":same?"Exact same lineage":"Witnessed repack";
    p.reason=width&&!widthPlan.folds.isEmpty()?QString("Same-basis SwiGLU contraction %1 → %2: byte-identical gate and up rows, exact same-dtype down-column sums. Real-arithmetic expert function is unchanged; finite-precision accumulation order may differ. Original router and protected bytes unchanged.").arg(a.intermediate).arg(binding.intermediate):width?QString("Exact intermediate mapping %1 → %2: only all-zero neutral pads or proven inert channels. Hidden basis, retained weight bytes and router are unchanged; no inference or whole-model quality claim.").arg(a.intermediate).arg(binding.intermediate):numeric?QString("Same-basis numeric clone %1 → %2. Round-to-nearest, ties to even. %3 values rounded; maximum absolute scalar error %4. No inference or quality claim; router unchanged.").arg(a.precision,binding.precision).arg(p.roundedScalars).arg(p.maxAbsError,0,'g',10):"Exact projection byte replacement only. No training; router and all other bytes stay unchanged. Model quality is not established.";
    if(destination.isEmpty())return p;
    require(destination.endsWith(".safetensors",Qt::CaseInsensitive)&&!QFileInfo::exists(destination),"Choose a new .safetensors destination; existing files cannot be replaced");
    QTemporaryFile stage(QFileInfo(destination).absolutePath()+"/.weightlab-transfer-XXXXXX");
    require(stage.open(),"Cannot create a private stage beside destination");
    // Stream target sequentially from 0 to m.fileBytes once: authenticate full target
    // identity into targetFullSha while hashing every written byte into expectedOutputSha.
    QCryptographicHash targetFullSha(QCryptographicHash::Sha256),expectedOutputSha(QCryptographicHash::Sha256);
    auto copyProtected=[&](U64 offset,U64 size){if(!size)return;
        streamSegment(target,offset,size,nullptr,&stage,progress,"Copying protected bytes",&targetFullSha,&expectedOutputSha);};
    cursor=0;
    for(int ei=0;ei<edits.size();++ei){
        const auto&e=edits[ei];
        copyProtected(cursor,e.dst.offset-cursor);
        p.ranges[ei].before=hashSegment(target,e.dst.offset,e.dst.size,nullptr,nullptr,progress,"Reading planned target range",nullptr,0,&targetFullSha);
        if(width){require(mapWidthProjection(archive,e.src,e.dst,widthPlan,a.intermediate,a.hidden,e.fromHash,&stage,progress,&expectedOutputSha)==e.after,"Width donor changed during staging");}
        else if(numeric){
            auto out=convertProjection(archive,e.src,e.dst,e.fromHash,&stage,progress,&expectedOutputSha);
            require(!out.overflow&&out.hash==e.after,"Archive changed while staging numeric conversion");
        }else require(hashSegment(archive,e.src.offset,e.src.bytes,&e.dst,&stage,progress,"Staging expert projection",nullptr,0,&expectedOutputSha)==e.after,"Archive changed while staging");
        cursor=e.dst.offset+e.dst.size;
    }
    copyProtected(cursor,m.fileBytes-cursor);
    require(QString::fromLatin1(targetFullSha.result().toHex())==binding.sha&&U64(target.size())==m.fileBytes,"Target changed while staging");
    const QString expectedSha=QString::fromLatin1(expectedOutputSha.result().toHex());
    require(stage.flush()&&U64(stage.size())==m.fileBytes,"Incomplete staged checkpoint");
    auto path=stage.fileName();stage.close();
    {
        QFile verify(path);require(verify.open(QIODevice::ReadOnly),"Cannot reopen staged checkpoint");
        auto out=readModelOpen(verify,path,progress);require(out.format==m.format&&out.headerHash==m.headerHash,"Staged checkpoint header differs");
        QCryptographicHash outputSha(QCryptographicHash::Sha256);
        cursor=0;
        for(const auto&e:edits){
            if(e.dst.offset>cursor)streamSegment(verify,cursor,e.dst.offset-cursor,nullptr,nullptr,progress,"Verifying protected bytes",&outputSha);
            require(hashSegment(verify,e.dst.offset,e.dst.size,&e.dst,nullptr,progress,"Verifying staged expert",nullptr,0,&outputSha)==e.after,"Projection readback mismatch");
            cursor=e.dst.offset+e.dst.size;
        }
        if(m.fileBytes>cursor)streamSegment(verify,cursor,m.fileBytes-cursor,nullptr,nullptr,progress,"Verifying protected bytes",&outputSha);
        p.outputSha=QString::fromLatin1(outputSha.result().toHex());
        require(U64(verify.size())==m.fileBytes&&p.outputSha==expectedSha,"Protected bytes failed independent readback");
    }
    report(progress,"Committing new checkpoint",1,1);
    require(!QFileInfo::exists(destination),"A destination appeared before commit; nothing overwritten");
    require(stage.rename(destination),"Cannot commit staged checkpoint: "+stage.errorString());stage.setAutoRemove(false);
    p.output=destination;return p;
}
