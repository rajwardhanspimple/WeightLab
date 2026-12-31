#include "float-transfer.inc"
#include "quant-transfer.inc"
#include "neutral-width.inc"
QJsonObject inspectExactWidth(const QString&path,int requested,const Progress&pg){
    QFile f(path);require(f.open(QIODevice::ReadOnly),readError(path));auto m=readModelOpen(f,path,pg);require(m.verifiedArchive&&!m.stale,"A verified .moex v2 expert archive is required");
    auto src=parseBinding(m.archiveManifest["source"].toObject());require(!isQuantPrecision(src.precision),"Exact pair folding does not support packed quantization or scale sidecars");require(requested>=1&&requested<src.intermediate,"Choose a strictly smaller positive intermediate width");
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
    for(const auto&r:ranges){
        QJsonObject obj{{"role",r.role},{"dtype",r.dtype},
            {"start",double(r.offset)},{"endExclusive",double(r.offset+r.length)},
            {"beforeSHA256",r.before},{"afterSHA256",r.after},{"changesBytes",r.before!=r.after}};
        if(!r.shard.isEmpty())obj["shard"]=r.shard;
        rangeArray.append(obj);
    }
    QJsonObject out{{"schema","weightlab.native-transfer/1"},{"decision",verdict},{"allowed",allowed},
        {"reason",reason},{"sourceCheckpoint",sourceSha},{"sourceSlot",from},{"targetCheckpoint",targetSha},
        {"targetSlot",to},{"archiveManifestSHA256",manifest},{"differences",QJsonArray::fromStringList(differences)},
        {"conversion",QJsonObject{{"sourcePrecision",sourcePrecision},{"targetPrecision",targetPrecision},{"rounding",sourcePrecision==targetPrecision?"none":"nearest, ties to even"},{"maxAbsError",maxAbsError},{"roundedScalars",double(roundedScalars)}}},{"intermediateMapping",widthMapping},{"ranges",rangeArray},{"plannedBytes",double(plannedBytes)},{"protectedBytes",double(protectedBytes)},
        {"outputSHA256",outputSha},{"router","unchanged"},{"training",false},{"quality","unvalidated"}};
    if(sharded){
        out["sharded"]=true;
        out["targetVerification"]="index-sha256-and-planned-ranges";
        if(!shardReceipts.isEmpty()){
            out["shards"]=shardReceipts;
            out["untouchedShardPolicy"]=copyUntouchedShards?"independent-copy":"hard-link-or-copy";
            bool anyHardLinked=false;
            for(const auto&v:shardReceipts)if(v.toObject()["hardLinked"].toBool())anyHardLinked=true;
            if(anyHardLinked){
                out["hardLinkNotice"]="One or more untouched shards are hard-linked to the source checkpoint; external in-place edits to linked output shards will mutate the source files. Re-stage with copyUntouchedShards=true if independent output files are required.";
            }
        }
    }
    return out;
}
TransferPlan transferExpert(const QString& archivePath,const QString& targetPath,const Binding& binding,
        int slot,const QString&destination,const QString&expectedManifest,const Progress&progress,bool allowCrossArch,
        bool copyUntouchedShards){
    TransferPlan p;
    p.copyUntouchedShards=copyUntouchedShards;
    QFile archive(archivePath);
    require(archive.open(QIODevice::ReadOnly),readError(archivePath));
    auto archiveModel=readModelOpen(archive,archivePath,progress);
    const bool manifestDisallowsStage=archiveModel.archiveManifest.contains("canStage")
            &&archiveModel.archiveManifest["canStage"]==QJsonValue(false);
    if(archiveModel.derivedOperator||archiveModel.kimiLatentCapsule||archiveModel.kimiResidualWrapper
            ||archiveModel.kimiMixture||manifestDisallowsStage){
        throw Error("Derived or read-only MOEX archive (canStage=false) cannot be staged into a checkpoint");
    }
    require(archiveModel.format=="MOEX v2"&&archiveModel.verifiedArchive,"A verified MOEX v2 archive is required");
    p.manifest=archiveModel.manifestHash;
    require(destination.isEmpty()||!expectedManifest.isEmpty(),"Review a verified transfer plan first");
    require(expectedManifest.isEmpty()||p.manifest==expectedManifest,"Archive changed since preview; compare again");
    const Binding a=parseBinding(archiveModel.archiveManifest["source"].toObject());
    const int from=archiveModel.archiveManifest["slot"].toInt(-1);
    const QString srcPrecision=a.precision;
    const int srcHidden=a.hidden,srcIntermediate=a.intermediate;
    const QString srcSha=a.sha;
    const QString srcProfile=a.source["profile"].toString();
    const QString shardedIndex=resolveShardedIndexPath(targetPath);
    const bool isSharded=!shardedIndex.isEmpty();
    QFile target;
    Model m;
    U64 totalTargetBytes=0;
    if(isSharded){
        m=readShardedModel(shardedIndex,progress);
        for(const auto&s:m.shards)totalTargetBytes=add(totalTargetBytes,s.bytes,"total shard bytes");
    }else{
        target.setFileName(targetPath);
        require(target.open(QIODevice::ReadOnly),readError(targetPath));
        m=readModelOpen(target,targetPath,progress);
        require(m.format=="SafeTensors"&&m.fileBytes<=MaxExactJson,"Only a single bound SafeTensors target within 64-bit JSON limits is supported");
        totalTargetBytes=m.fileBytes;
    }
    p.sharded=isSharded;
    if(srcProfile==ArchiveOnlyProfile||binding.source["profile"]==ArchiveOnlyProfile||m.readOnlySourceShard){
        p.verdict="Blocked";p.from=from;p.to=slot;
        p.reason="Export-only source or partial checkpoint: no target staging or router adaptation is supported. Archive verified; the target payload was not authenticated for this refused operation.";
        if(!destination.isEmpty())throw Error(p.reason);
        return p;
    }
    if(isSharded){
        require(m.headerHash==binding.sha,"Target sharded index SHA-256 does not match the trusted binding");
    }else if(destination.isEmpty()){
        require(hashSegment(target,0,m.fileBytes,nullptr,nullptr,progress,"Checking target identity")==binding.sha,
                "Target bytes do not match the trusted binding");
    }
    p.sourcePrecision=srcPrecision;p.targetPrecision=binding.precision;p.sourceSha=srcSha;p.targetSha=binding.sha;p.from=from;p.to=slot;p.protectedBytes=totalTargetBytes;
    auto reject=[&](const QString&reason){p.verdict="Blocked";p.reason=reason;
        if(!destination.isEmpty())throw Error(reason);
        return p;
    };
    if(slot<0||slot>=binding.count)return reject("Target expert slot does not exist.");
    const bool isCrossArch=(srcProfile==TranslatedProfile)||allowCrossArch;
    const bool same=(!isCrossArch)&&(a.sha==binding.sha);
    if(isCrossArch){
        if(srcHidden!=binding.hidden||srcIntermediate!=binding.intermediate)
            return reject("Cross-architecture translated expert geometry disagrees with target slot hidden/intermediate dimensions.");
        p.differences<<"cross-architecture";
        if(srcSha!=binding.sha)p.differences<<"sha256";
    }else{
        const QStringList invariants{"profile","checkpoint","revision","basisSha256","layer","expertIds","topK","hidden","router"};
        for(const auto&k:invariants)if(a.source.value(k)!=binding.source.value(k))p.differences<<k;
        if(!p.differences.empty())return reject("Different basis, graph, lineage or routing: no validated no-training mapping for "+p.differences.join(", ")+".");
        if(same&&a.source!=binding.source)return reject("Bindings conflict for the same checkpoint digest.");
        if(!same&&!isSharded&&m.conversionParent!=a.sha)return reject("Target has no matching declared conversion parent.");
        if(a.layout!=binding.layout)p.differences<<"layout";
        if(!same)p.differences<<"sha256";
    }
    const bool numeric=srcPrecision!=binding.precision;
    const bool quantConv=numeric&&(isQuantPrecision(srcPrecision)||isQuantPrecision(binding.precision));
    if(numeric)p.differences<<"precision";
    const bool width=(!isCrossArch)&&(srcIntermediate!=binding.intermediate);WidthPlan widthPlan;
    if(width){
        p.differences<<"intermediate";
        if(numeric||isQuantPrecision(srcPrecision))return reject("Width mapping supports unchanged F32/F16/BF16 precision only; mixed precision and quantized graphs are not supported.");
        widthPlan=neutralWidthPlan(archive,archiveModel,a,binding,progress);
        if(!widthPlan.error.isEmpty())return reject(widthPlan.error);
        QJsonArray destToSource;for(int old:widthPlan.map)destToSource.append(old<0?QJsonValue(QJsonValue::Null):QJsonValue(old));
        p.widthMapping={{"sourceWidth",a.intermediate},{"targetWidth",binding.intermediate},{"destinationToSource",destToSource},
            {"omitted",widthPlan.omitted},{"padding","null = all-positive-zero channel"},{"operator","bias-free SwiGLU"},{"hiddenBasis","unchanged"}};
        if(!widthPlan.folds.isEmpty())p.widthMapping["foldedPairs"]=widthPlan.folds;
    }
    const auto dst=boundSlot(m,binding,slot);
    QVector<Spec> witness;
    if(!isCrossArch)witness=boundSlot(m,binding,from);
    // Precompute quantized conversions across all three projections (gate, up, down) when needed.
    QMap<QString,QByteArray> convertedBuffers;
    QMap<QString,QString> convertedHashes;
    if(quantConv){
        for(const QString&proj:QStringList{"gate","up","down"}){
            const U64 rows=proj=="down"?U64(binding.hidden):U64(binding.intermediate);
            const U64 cols=proj=="down"?U64(binding.intermediate):U64(binding.hidden);
            const DecodedProjection dec=decodeArchiveProjection(archive,archiveModel,proj,srcPrecision,rows,cols,progress);
            const EncodedProjection enc=encodeTargetProjection(dec,proj,binding.precision,progress);
            if(enc.overflow)return reject("Quantized conversion overflows target precision: "+proj+".");
            p.maxAbsError=qMax(p.maxAbsError,enc.maxError);p.roundedScalars+=enc.rounded;
            for(auto it=enc.roleBytes.cbegin();it!=enc.roleBytes.cend();++it)convertedBuffers[it.key()]=it.value();
            for(auto it=enc.roleHashes.cbegin();it!=enc.roleHashes.cend();++it)convertedHashes[it.key()]=it.value();
        }
    }else{
        require(dst.size()==archiveModel.tensors.size(),"Missing projection dependency");
    }
    if(!isCrossArch)require(dst.size()==witness.size(),"Missing witness projection dependency");
    auto hashTargetRange=[&](const Spec&sp,const QString&phase)->QString{
        if(isSharded){
            require(sp.shard>=0&&sp.shard<m.shards.size(),"Invalid target shard index");
            QFile sf(m.shards[sp.shard].path);require(sf.open(QIODevice::ReadOnly),readError(m.shards[sp.shard].path));
            return hashSegment(sf,sp.offset,sp.size,nullptr,nullptr,progress,phase);
        }
        return hashSegment(target,sp.offset,sp.size,nullptr,nullptr,progress,phase);
    };
    struct Edit {Spec dst;Tensor src;QString fromHash,after;bool useBuffer=false;};
    QVector<Edit> edits;
    auto chunks=archiveModel.archiveManifest["chunks"].toArray();
    for(int i=0;i<dst.size();++i){
        auto d=dst[i];
        QString after,sourceDigest;
        Tensor t;
        bool useBuffer=false;
        if(quantConv){
            require(convertedBuffers.contains(d.role)&&convertedHashes.contains(d.role),"Missing converted quantized role: "+d.role);
            require(U64(convertedBuffers[d.role].size())==d.size,"Converted role byte size disagrees with target slot: "+d.role);
            after=convertedHashes[d.role];
            useBuffer=true;
        }else{
            t=archiveModel.tensors[i];
            after=hexHash(chunks[i].toObject()["sha256"]);
            sourceDigest=after;
            require(t.name==d.role&&(width||t.shape==d.shape),"Different projection geometry: "+d.role);
            if(width){require(t.dtype==d.dtype,"Width transport precision mismatch");after=mapWidthProjection(archive,t,d,widthPlan,a.intermediate,a.hidden,sourceDigest,nullptr,progress);}
            else if(numeric){
                if(qMax(t.bytes,d.size)>32*MiB)return reject("Canonical conversion limit: 32 MiB per projection.");
                auto converted=convertProjection(archive,t,d,sourceDigest,nullptr,progress);
                if(converted.overflow)return reject("Numeric conversion overflows target precision: "+d.role+".");
                after=converted.hash;p.maxAbsError=qMax(p.maxAbsError,converted.maxError);p.roundedScalars+=converted.rounded;
            }else require(t.dtype==d.dtype&&t.bytes==d.size,"Different projection encoding: "+d.role);
        }
        if(!isCrossArch){
            if(hashTargetRange(witness[i],"Checking original expert witness")!=after)
                return reject("Target does not reproduce archived source slot for "+d.role+"; lineage metadata alone is not proof.");
        }
        edits.append({d,t,sourceDigest,after,useBuffer});
    }
    std::sort(edits.begin(),edits.end(),[](const Edit&x,const Edit&y){return x.dst.shard!=y.dst.shard?x.dst.shard<y.dst.shard:x.dst.offset<y.dst.offset;});
    QMap<int,U64> cursors;
    for(const auto&e:edits){
        const auto&d=e.dst;
        const U64 shardLimit=isSharded?m.shards[d.shard].bytes:m.fileBytes;
        const U64 cur=cursors.value(d.shard,0);
        require(d.offset>=cur&&d.size<=shardLimit&&d.offset<=shardLimit-d.size,"Overlapping or out-of-bounds edit");
        auto before=(isSharded||destination.isEmpty())?hashTargetRange(d,"Reading planned target range"):QString();
        p.ranges.append({d.role,d.dtype,before,e.after,d.offset,d.size,d.shardName});
        p.plannedBytes=add(p.plannedBytes,d.size,"planned bytes");
        cursors[d.shard]=d.offset+d.size;
    }
    p.protectedBytes=totalTargetBytes-p.plannedBytes;p.allowed=true;
    p.verdict=isCrossArch?"Translated expert transfer":width?(binding.intermediate<a.intermediate?(widthPlan.folds.isEmpty()?"Witnessed inert-channel contraction":"Witnessed duplicate-channel contraction"):"Witnessed neutral-channel expansion"):numeric?"Witnessed numeric conversion":same?"Exact same lineage":"Witnessed repack";
    p.reason=isCrossArch?(isSharded?QString("Cross-architecture translated expert transfer (%1 → %2). Archive manifest and chunks verified by SHA-256; target index SHA-256 verified against binding and planned target tensor byte ranges read/hashed (full target shards are not whole-file SHA-256 verified against external digests); router and protected bytes unchanged.").arg(srcPrecision,binding.precision):QString("Cross-architecture translated expert transfer (%1 → %2). Archive manifest, chunks, and target checkpoint verified by SHA-256; router and protected bytes unchanged.").arg(srcPrecision,binding.precision)):width&&!widthPlan.folds.isEmpty()?QString("Same-basis SwiGLU contraction %1 → %2: byte-identical gate and up rows, exact same-dtype down-column sums. Real-arithmetic expert function is unchanged; finite-precision accumulation order may differ. Original router and protected bytes unchanged.").arg(a.intermediate).arg(binding.intermediate):width?QString("Exact intermediate mapping %1 → %2: only all-zero neutral pads or proven inert channels. Hidden basis, retained weight bytes and router are unchanged; no inference or whole-model quality claim.").arg(a.intermediate).arg(binding.intermediate):numeric?QString("Same-basis numeric clone %1 → %2. Round-to-nearest, ties to even. %3 values rounded; maximum absolute scalar error %4. No inference or quality claim; router unchanged.").arg(srcPrecision,binding.precision).arg(p.roundedScalars).arg(p.maxAbsError,0,'g',10):"Exact projection byte replacement only. No training; router and all other bytes stay unchanged. Model quality is not established.";
    if(!isCrossArch&&isSharded){
        p.reason+=" Target index SHA-256 verified against binding and planned target tensor byte ranges read/hashed (untouched shards are not whole-file SHA-256 verified against external digests).";
    }
    if(destination.isEmpty())return p;
    auto writeEditPayload=[&](const Edit&e,QIODevice*out,QCryptographicHash*extraSha=nullptr){
        if(e.useBuffer){
            const QByteArray&buf=convertedBuffers[e.dst.role];
            require(digest(buf)==e.after&&out->write(buf)==buf.size(),"Failed writing converted quantized projection: "+e.dst.role);
            noteWrite(U64(buf.size()));
            if(extraSha){extraSha->addData(buf);noteSha(U64(buf.size()));}
        }else if(width){
            require(mapWidthProjection(archive,e.src,e.dst,widthPlan,a.intermediate,a.hidden,e.fromHash,out,progress,extraSha)==e.after,"Width donor changed during staging");
        }else if(numeric){
            auto outRes=convertProjection(archive,e.src,e.dst,e.fromHash,out,progress,extraSha);
            require(!outRes.overflow&&outRes.hash==e.after,"Archive changed while staging numeric conversion");
        }else{
            require(hashSegment(archive,e.src.offset,e.src.bytes,&e.dst,out,progress,"Staging expert projection",nullptr,0,extraSha)==e.after,"Archive changed while staging");
        }
    };
    if(isSharded){
        QVector<ShardPatchEdit> patchEdits;patchEdits.reserve(edits.size());
        for(const auto&e:edits){
            patchEdits.append({e.dst.shard,e.dst.offset,e.dst.size,e.dst,e.after,[&,e](QIODevice*out){writeEditPayload(e,out);}});
        }
        const ShardedCommitResult committed=commitShardedCoW(m,destination,patchEdits,progress,copyUntouchedShards);
        p.output=committed.outputDir;p.outputSha=committed.indexSha;p.shardReceipts=committed.shardReceipts;
        return p;
    }
    require(destination.endsWith(".safetensors",Qt::CaseInsensitive)&&!QFileInfo::exists(destination),"Choose a new .safetensors destination; existing files cannot be replaced");
    QTemporaryFile stage(QFileInfo(destination).absolutePath()+"/.weightlab-transfer-XXXXXX");
    require(stage.open(),"Cannot create a private stage beside destination");
    // Stream target sequentially from 0 to m.fileBytes once: authenticate full target
    // identity into targetFullSha while hashing every written byte into expectedOutputSha.
    QCryptographicHash targetFullSha(QCryptographicHash::Sha256),expectedOutputSha(QCryptographicHash::Sha256);
    auto copyProtected=[&](U64 offset,U64 size){if(!size)return;
        streamSegment(target,offset,size,nullptr,&stage,progress,"Copying protected bytes",&targetFullSha,&expectedOutputSha);};
    U64 cursor=0;
    for(int ei=0;ei<edits.size();++ei){
        const auto&e=edits[ei];
        copyProtected(cursor,e.dst.offset-cursor);
        p.ranges[ei].before=hashSegment(target,e.dst.offset,e.dst.size,nullptr,nullptr,progress,"Reading planned target range",nullptr,0,&targetFullSha);
        writeEditPayload(e,&stage,&expectedOutputSha);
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
