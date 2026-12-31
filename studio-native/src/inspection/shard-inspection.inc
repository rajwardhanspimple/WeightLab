// Native, inspection-only HF SafeTensors index support. No URLs or remote code.
namespace {
QString localShardPath(const QString&indexPath,const QString&name){
    // Accept ordinary shard basenames only, never paths or alternate data streams.
    static const QRegularExpression allowed("^[A-Za-z0-9][A-Za-z0-9._-]{0,190}\\.safetensors$");
    require(allowed.match(name).hasMatch(),"Index must reference a local .safetensors basename: "+name);
    QFileInfo rootInfo(QFileInfo(indexPath).absolutePath());
    const QString root=rootInfo.canonicalFilePath();require(!root.isEmpty(),"Cannot resolve shard folder");
    QFileInfo file(QDir(root).filePath(name));
    require(file.isFile()&&!file.isSymLink()&&file.canonicalPath()==root,"Missing or linked shard: "+name+" (use a materialized local set)");
    return file.canonicalFilePath();
}
Model readShardedModel(const QString&path,const Progress&progress){
    QFile index(path);require(index.open(QIODevice::ReadOnly),readError(path));
    constexpr U64 MaxIndex=32*MiB,MaxCombinedHeaders=128*MiB;
    const qint64 n=index.size();require(n>1&&U64(n)<=MaxIndex,"Index exceeds 32 MiB or is empty");
    auto buf=exact(index,0,U64(n));auto parsed=object(buf);
    require(parsed["weight_map"].isObject(),"Missing weight_map object");
    const auto weights=parsed["weight_map"].toObject();require(!weights.isEmpty()&&U64(weights.size())<=MaxTensorCount,"Index tensor count outside inspection budget");
    const auto metadata=parsed.value("metadata");require(metadata.isUndefined()||metadata.isObject(),"Invalid index metadata");
    Model set;set.path=QFileInfo(path).absoluteFilePath();set.canonicalPath=canonicalFilePathOrAbs(path);set.filename=QFileInfo(path).fileName();
    set.format="SafeTensors set";set.architecture="Local sharded topology";set.provenance="Local index + shard headers · no runtime inference";
    set.indexBytes=U64(n);set.headerHash=digest(buf);set.headerBytes=U64(n);set.fileBytes=U64(n);
    set.modifiedMs=index.fileTime(QFileDevice::FileModificationTime).toMSecsSinceEpoch();
    set.metadataChangeMs=fileMetadataChangeMs(index);
    QMap<QString,QSet<QString>> membership;QSet<QString>folded;
    for(auto it=weights.constBegin();it!=weights.constEnd();++it){
        require(!it.key().isEmpty()&&it.key()!="__metadata__"&&it.value().isString(),"Invalid indexed tensor or shard name");
        const QString shard=it.value().toString();
        if(!membership.contains(shard)){
            require(membership.size()<512&&!folded.contains(shard.toCaseFolded()),"Too many or ambiguous case-only shard names");
            folded.insert(shard.toCaseFolded());
        }
        membership[shard].insert(it.key());
    }
    U64 combinedHeaders=0;
    for(auto it=membership.constBegin();it!=membership.constEnd();++it){
        report(progress,"Reading local shard "+it.key(),set.shards.size(),membership.size());
        auto p=localShardPath(set.path,it.key());QFile f(p);require(f.open(QIODevice::ReadOnly),readError(it.key()));
        require(f.size()>=10,"Shard too small");auto pre=exact(f,0,8);const U64 h=qFromLittleEndian<quint64>(reinterpret_cast<const uchar*>(pre.constData()));
        require(h<=MaxHeader&&combinedHeaders<=MaxCombinedHeaders&&h+8<=MaxCombinedHeaders-combinedHeaders,"Shard-set header budget exceeded");
        combinedHeaders+=h+8;auto m=readModelOpen(f,p,progress);
        require(m.format=="SafeTensors"&&m.headerBytes==h+8,"Index member is not an unmodified SafeTensors shard");
        require(m.tensors.size()==it.value().size(),"Index membership count differs for "+it.key());
        int idx=set.shards.size();set.shards.append({it.key(),p,m.headerHash,m.fileBytes,m.headerBytes,m.modifiedMs,m.metadataChangeMs,m.verifiedMetadata});
        set.fileBytes=add(set.fileBytes,m.fileBytes,"total shard file sizes");
        for(auto&t:m.tensors){require(it.value().contains(t.name),"Tensor is missing or assigned to a different shard: "+t.name);
            t.shard=idx;set.tensors.append(std::move(t));}
        require(localShardPath(set.path,it.key())==p,"Shard changed during inspection; reopen");
    }
    set.index();require(set.tensors.size()==weights.size(),"Incomplete tensor index");
    auto total=metadata.toObject().value("total_size");
    if(!total.isUndefined())require(integer(total,0,MaxExactJson,"total_size")==set.storageBytes,"Index total_size disagrees with stored tensor bytes");
    require(U64(index.size())==set.indexBytes&&index.fileTime(QFileDevice::FileModificationTime).toMSecsSinceEpoch()==set.modifiedMs&&fileMetadataChangeMs(index)==set.metadataChangeMs&&hashSegment(index,0,set.indexBytes,nullptr,nullptr,progress,"Rechecking local index")==set.headerHash,"Index changed during inspection");
    set.verifiedMetadata=true;
    return set;
}
}
