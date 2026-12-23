// Included by core.cpp to share its single graph validator and checked streaming I/O.
QJsonObject TransferPlan::json()const {
    QJsonArray rangeArray;
    for(const auto&r:ranges)rangeArray.append(QJsonObject{{"role",r.role},{"dtype",r.dtype},
        {"start",double(r.offset)},{"endExclusive",double(r.offset+r.length)},
        {"beforeSHA256",r.before},{"afterSHA256",r.after},{"changesBytes",r.before!=r.after}});
    return {{"schema","weightlab.native-transfer/1"},{"decision",verdict},{"allowed",allowed},
        {"reason",reason},{"sourceCheckpoint",sourceSha},{"sourceSlot",from},{"targetCheckpoint",targetSha},
        {"targetSlot",to},{"archiveManifestSHA256",manifest},{"differences",QJsonArray::fromStringList(differences)},
        {"ranges",rangeArray},{"plannedBytes",double(plannedBytes)},{"protectedBytes",double(protectedBytes)},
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
    require(m.format=="SafeTensors"&&m.fileBytes<=MaxPortable,"Only a single bound SafeTensors target up to 4 GiB is supported");
    require(hashSegment(target,0,m.fileBytes,nullptr,nullptr,progress,"Checking target identity")==binding.sha,
            "Target bytes do not match the trusted binding");
    p.sourceSha=a.sha;p.targetSha=binding.sha;p.from=from;p.to=slot;p.protectedBytes=m.fileBytes;
    auto reject=[&](const QString&reason){p.verdict="Blocked";p.reason=reason;
        if(!destination.isEmpty())throw Error(reason);
        return p;
    };
    if(slot<0||slot>=binding.count)return reject("Target expert slot does not exist.");
    const QStringList invariants{"profile","checkpoint","revision","basisSha256","layer","expertIds","topK","hidden","intermediate","router"};
    for(const auto&k:invariants)if(a.source.value(k)!=binding.source.value(k))p.differences<<k;
    if(!p.differences.empty())return reject("Different basis, graph, lineage or routing: no validated no-training mapping for "+p.differences.join(", ")+".");
    const bool same=a.sha==binding.sha;
    if(same&&a.source!=binding.source)return reject("Bindings conflict for the same checkpoint digest.");
    if(!same&&m.conversionParent!=a.sha)return reject("Target has no matching declared conversion parent.");
    if(a.precision!=binding.precision)return reject("Different precisions require an explicitly verified numeric converter; this release only copies exact bytes.");
    if(a.layout!=binding.layout)p.differences<<"layout";
    if(!same)p.differences<<"sha256";
    const auto dst=boundSlot(m,binding,slot),witness=boundSlot(m,binding,from);
    require(dst.size()==archiveModel.tensors.size()&&dst.size()==witness.size(),"Missing projection dependency");
    struct Edit {Spec dst;Tensor src;QString after;};
    QVector<Edit> edits;
    auto chunks=archiveModel.archiveManifest["chunks"].toArray();
    for(int i=0;i<dst.size();++i){
        auto d=dst[i];auto t=archiveModel.tensors[i];QString after=hexHash(chunks[i].toObject()["sha256"]);
        require(t.name==d.role&&t.dtype==d.dtype&&t.shape==d.shape&&t.bytes==d.size,"Different projection geometry or encoding: "+d.role);
        if(hashSegment(target,witness[i].offset,d.size,nullptr,nullptr,progress,"Checking original expert witness")!=after)
            return reject("Target does not reproduce archived source slot for "+d.role+"; lineage metadata alone is not proof.");
        edits.append({d,t,after});
    }
    std::sort(edits.begin(),edits.end(),[](const Edit&a,const Edit&b){return a.dst.offset<b.dst.offset;});
    U64 cursor=0;
    for(const auto&e:edits){const auto&d=e.dst;require(d.offset>=cursor&&d.offset+d.size<=m.fileBytes,"Overlapping or out-of-bounds edit");
        auto before=hashSegment(target,d.offset,d.size,nullptr,nullptr,progress,"Reading planned target range");
        p.ranges.append({d.role,d.dtype,before,e.after,d.offset,d.size});p.plannedBytes+=d.size;cursor=d.offset+d.size;
    }
    p.protectedBytes=m.fileBytes-p.plannedBytes;p.allowed=true;p.verdict=same?"Exact same lineage":"Witnessed repack";
    p.reason="Exact projection byte replacement only. No training; router and all other bytes stay unchanged. Model quality is not established.";
    if(destination.isEmpty())return p;
    require(destination.endsWith(".safetensors",Qt::CaseInsensitive)&&!QFileInfo::exists(destination),"Choose a new .safetensors destination; existing files cannot be replaced");
    QTemporaryFile stage(QFileInfo(destination).absolutePath()+"/.weightlab-transfer-XXXXXX");
    require(stage.open(),"Cannot create a private stage beside destination");
    // Keep independent expected digests of all protected gaps as they are copied.
    struct Protected {U64 offset,length;QString sha;};QVector<Protected> protectedRanges;
    auto copyProtected=[&](U64 offset,U64 size){if(!size)return;
        protectedRanges.append({offset,size,hashSegment(target,offset,size,nullptr,&stage,progress,"Copying protected bytes")});};
    cursor=0;
    for(const auto&e:edits){
        copyProtected(cursor,e.dst.offset-cursor);
        require(hashSegment(archive,e.src.offset,e.src.bytes,&e.dst,&stage,progress,"Staging expert projection")==e.after,"Archive changed while staging");
        cursor=e.dst.offset+e.dst.size;
    }
    copyProtected(cursor,m.fileBytes-cursor);
    require(hashSegment(target,0,m.fileBytes,nullptr,nullptr,progress,"Rechecking target")==binding.sha&&U64(target.size())==m.fileBytes,"Target changed while staging");
    require(stage.flush()&&U64(stage.size())==m.fileBytes,"Incomplete staged checkpoint");
    auto path=stage.fileName();stage.close();
    {
        QFile verify(path);require(verify.open(QIODevice::ReadOnly),"Cannot reopen staged checkpoint");
        auto out=readModelOpen(verify,path,progress);require(out.format==m.format&&out.headerHash==m.headerHash,"Staged checkpoint header differs");
        for(const auto&r:protectedRanges){
            require(hashSegment(verify,r.offset,r.length,nullptr,nullptr,progress,"Verifying protected bytes")==r.sha
                    &&hashSegment(target,r.offset,r.length,nullptr,nullptr,progress,"Comparing original protected bytes")==r.sha,
                    "Protected bytes failed independent readback");
        }
        for(const auto&e:edits)require(hashSegment(verify,e.dst.offset,e.dst.size,&e.dst,nullptr,progress,"Verifying staged expert")==e.after,"Projection readback mismatch");
        p.outputSha=hashSegment(verify,0,m.fileBytes,nullptr,nullptr,progress,"Hashing verified checkpoint copy");
    }
    report(progress,"Committing new checkpoint",1,1);
    require(!QFileInfo::exists(destination),"A destination appeared before commit; nothing overwritten");
    require(stage.rename(destination),"Cannot commit staged checkpoint: "+stage.errorString());stage.setAutoRemove(false);
    p.output=destination;return p;
}
