// Copy-on-write sharded SafeTensors writer. Never modifies source files in place;
// stages modified shards into temporary files, hard-links (default) or independently
// copies (when copyUntouchedShards=true) untouched shards verbatim, updates
// model.safetensors.index.json atomically, and verifies SHA-256 readback.
// Note: When untouched shards are hard-linked, external tools modifying an output
// shard in place will also mutate the original source shard; pass copyUntouchedShards=true
// whenever fully independent output files are required.
namespace {
QString resolveShardedIndexPath(const QString& path){
    if(path.endsWith(".safetensors.index.json",Qt::CaseInsensitive))return path;
    QFileInfo fi(path);
    if(fi.isDir()){
        const QString candidate=QDir(fi.absoluteFilePath()).filePath("model.safetensors.index.json");
        if(QFileInfo::exists(candidate))return candidate;
    }
    return {};
}
struct ShardedDestination{QString dir,indexName,indexPath;};
ShardedDestination resolveShardedDestination(const QString&destination,const QString&sourceIndexPath){
    require(!destination.isEmpty(),"Destination directory is required for sharded staging");
    ShardedDestination out;
    if(destination.endsWith(".safetensors.index.json",Qt::CaseInsensitive)){
        QFileInfo fi(destination);
        out.dir=fi.absolutePath();
        out.indexName=fi.fileName();
    }else{
        out.dir=QFileInfo(destination).absoluteFilePath();
        out.indexName=QFileInfo(sourceIndexPath).fileName();
    }
    require(!out.indexName.isEmpty()&&!out.indexName.contains('/')&&!out.indexName.contains('\\'),"Invalid sharded index filename");
    QFileInfo dirInfo(out.dir);
    require(!dirInfo.exists()&&!dirInfo.isSymLink(),"Destination directory already exists or is a symlink; never overwrite");
    const QString srcDir=QFileInfo(sourceIndexPath).absolutePath();
    require(dirInfo.absoluteFilePath()!=srcDir,"Destination directory cannot be the source checkpoint directory");
    QFileInfo parentInfo(dirInfo.absolutePath());
    require(parentInfo.exists()&&parentInfo.isDir(),"Parent directory for sharded output does not exist");
    out.indexPath=QDir(out.dir).filePath(out.indexName);
    return out;
}
bool tryHardLink(const QString&src,const QString&dst){
#ifdef Q_OS_WIN
    const QString s=QDir::toNativeSeparators(src),d=QDir::toNativeSeparators(dst);
    return CreateHardLinkW(reinterpret_cast<const wchar_t*>(d.utf16()),reinterpret_cast<const wchar_t*>(s.utf16()),nullptr)!=0;
#else
    return ::link(QFile::encodeName(src).constData(),QFile::encodeName(dst).constData())==0;
#endif
}
struct UntouchedShardResult{QString sha;bool hardLinked=false;};
UntouchedShardResult linkOrCopyUntouchedShard(const QString&srcPath,const QString&dstPath,U64 expectedBytes,const QString&expectedHeaderHash,U64 expectedHeaderBytes,const Progress&pg,const QString&shardName,bool copyUntouchedShards){
    QFileInfo srcInfo(srcPath);
    require(srcInfo.isFile()&&!srcInfo.isSymLink(),"Untouched shard must be a regular local file: "+shardName);
    QFile src(srcPath);
    require(src.open(QIODevice::ReadOnly)&&U64(src.size())==expectedBytes,"Cannot open untouched shard: "+shardName);
    require(hashSegment(src,0,expectedHeaderBytes,nullptr,nullptr,pg,"Checking untouched shard header "+shardName)==expectedHeaderHash,"Untouched shard header changed: "+shardName);
    if(!copyUntouchedShards&&tryHardLink(srcPath,dstPath)){
        QFileInfo dstInfo(dstPath);
        require(dstInfo.isFile()&&!dstInfo.isSymLink()&&U64(dstInfo.size())==expectedBytes,"Staged untouched shard invalid: "+shardName);
        QFile dst(dstPath);require(dst.open(QIODevice::ReadOnly)&&U64(dst.size())==expectedBytes,"Cannot reopen linked shard: "+shardName);
        require(hashSegment(dst,0,expectedHeaderBytes,nullptr,nullptr,pg,"Rechecking linked shard header "+shardName)==expectedHeaderHash,"Linked shard header mismatch: "+shardName);
        return {hashSegment(dst,0,expectedBytes,nullptr,nullptr,pg,"Verifying linked shard "+shardName),true};
    }
    require(src.seek(0)&&U64(src.size())==expectedBytes,"Cannot rewind untouched shard: "+shardName);
    QTemporaryFile tmp(QFileInfo(dstPath).absolutePath()+"/.weightlab-copy-XXXXXX");
    require(tmp.open(),"Cannot create temporary copy for untouched shard: "+shardName);
    const QString copySha=hashSegment(src,0,expectedBytes,nullptr,&tmp,pg,"Copying untouched shard "+shardName);
    require(U64(src.size())==expectedBytes&&hashSegment(src,0,expectedHeaderBytes,nullptr,nullptr,pg,"Rechecking source untouched shard header "+shardName)==expectedHeaderHash,"Untouched shard header changed during copy: "+shardName);
    require(tmp.flush()&&U64(tmp.size())==expectedBytes,"Untouched shard incomplete during copy: "+shardName);
    tmp.close();
    require(!QFileInfo::exists(dstPath)&&tmp.rename(dstPath),"Cannot place untouched shard in stage: "+shardName);
    tmp.setAutoRemove(false);
    QFileInfo dstInfo(dstPath);
    require(dstInfo.isFile()&&!dstInfo.isSymLink()&&U64(dstInfo.size())==expectedBytes,"Staged untouched shard invalid: "+shardName);
    QFile dst(dstPath);
    require(dst.open(QIODevice::ReadOnly)&&U64(dst.size())==expectedBytes,"Cannot reopen copied shard: "+shardName);
    require(hashSegment(dst,0,expectedHeaderBytes,nullptr,nullptr,pg,"Verifying copied shard header "+shardName)==expectedHeaderHash,"Copied shard header hash mismatch: "+shardName);
    const QString readbackSha=hashSegment(dst,0,expectedBytes,nullptr,nullptr,pg,"Verifying copied shard "+shardName);
    require(readbackSha==copySha,"Untouched shard SHA-256 readback mismatch: "+shardName);
    return {readbackSha,false};
}
struct ShardPatchEdit{
    int shard=-1;
    U64 offset=0,size=0;
    Spec dstSpec;
    QString expectedAfterSha;
    std::function<void(QIODevice*)> writePayload;
};
struct ShardedCommitResult{
    QString outputDir,indexPath,indexSha;
    QJsonArray shardReceipts;
};
ShardedCommitResult commitShardedCoW(const Model&m,const QString&destination,const QVector<ShardPatchEdit>&allEdits,const Progress&pg,bool copyUntouchedShards=false){
    require(m.format=="SafeTensors set"&&!m.shards.isEmpty(),"Copy-on-write shard commit requires a loaded SafeTensors set");
    const ShardedDestination dst=resolveShardedDestination(destination,m.path);
    QByteArray origIndexRaw;
    {
        QFile idx(m.path);require(idx.open(QIODevice::ReadOnly)&&U64(idx.size())==m.indexBytes,"Source index changed before sharded commit");
        origIndexRaw=exact(idx,0,m.indexBytes);
        require(digest(origIndexRaw)==m.headerHash,"Source index SHA-256 changed before sharded commit");
    }
    QMap<int,QVector<ShardPatchEdit>> byShard;
    for(const auto&e:allEdits){
        require(e.shard>=0&&e.shard<m.shards.size(),"Edit targets invalid shard index");
        byShard[e.shard].append(e);
    }
    for(auto it=byShard.begin();it!=byShard.end();++it){
        auto&vec=it.value();
        std::sort(vec.begin(),vec.end(),[](const ShardPatchEdit&a,const ShardPatchEdit&b){return a.offset<b.offset;});
        U64 cursor=0;const U64 limit=m.shards[it.key()].bytes;
        for(const auto&e:vec){
            require(e.offset>=cursor&&e.size<=limit&&e.offset<=limit-e.size,"Overlapping or out-of-bounds sharded edit");
            cursor=e.offset+e.size;
        }
    }
    QTemporaryDir stageDir(QFileInfo(dst.dir).absolutePath()+"/.weightlab-sharded-XXXXXX");
    require(stageDir.isValid(),"Cannot create private staging directory beside destination");
    QJsonArray receipts;
    for(int si=0;si<m.shards.size();++si){
        const auto&s=m.shards[si];
        require(localShardPath(m.path,s.name)==s.path,"Shard path invalid or symlink: "+s.name);
        const QString stagedShardPath=QDir(stageDir.path()).filePath(s.name);
        if(!byShard.contains(si)){
            const UntouchedShardResult res=linkOrCopyUntouchedShard(s.path,stagedShardPath,s.bytes,s.headerHash,s.headerBytes,pg,s.name,copyUntouchedShards);
            QJsonObject rec{{"name",s.name},{"modified",false},{"bytes",double(s.bytes)},{"sha256",res.sha},
                            {"storage",res.hardLinked?"hard-link":"independent-copy"},{"hardLinked",res.hardLinked}};
            if(res.hardLinked){
                rec["warning"]="Hard-linked to source shard; in-place modification by external tools will also mutate the source file. Pass copyUntouchedShards=true for independent copies.";
            }
            receipts.append(rec);
            continue;
        }
        const auto&edits=byShard.constFind(si).value();
        QFile srcShard(s.path);
        require(srcShard.open(QIODevice::ReadOnly)&&U64(srcShard.size())==s.bytes,"Cannot open modified shard source: "+s.name);
        require(hashSegment(srcShard,0,s.headerBytes,nullptr,nullptr,pg,"Checking modified shard header "+s.name)==s.headerHash,"Modified shard header changed: "+s.name);
        QTemporaryFile tmpShard(stageDir.path()+"/.weightlab-shard-XXXXXX");
        require(tmpShard.open(),"Cannot create private stage for shard: "+s.name);
        struct ProtectedGap{U64 offset,length;QString sha;};
        QVector<ProtectedGap> gaps;
        auto copyGap=[&](U64 offset,U64 len){
            if(!len)return;
            gaps.append({offset,len,hashSegment(srcShard,offset,len,nullptr,&tmpShard,pg,"Copying protected bytes in "+s.name)});
        };
        U64 cursor=0;
        for(const auto&e:edits){
            copyGap(cursor,e.offset-cursor);
            e.writePayload(&tmpShard);
            cursor=e.offset+e.size;
        }
        copyGap(cursor,s.bytes-cursor);
        require(U64(srcShard.size())==s.bytes&&hashSegment(srcShard,0,s.headerBytes,nullptr,nullptr,pg,"Rechecking source shard header "+s.name)==s.headerHash,"Source shard changed during staging: "+s.name);
        require(tmpShard.flush()&&U64(tmpShard.size())==s.bytes,"Incomplete staged shard: "+s.name);
        const QString tmpShardPath=tmpShard.fileName();
        tmpShard.close();
        QString shardOutSha;
        {
            QFile verify(tmpShardPath);
            require(verify.open(QIODevice::ReadOnly)&&U64(verify.size())==s.bytes,"Cannot reopen staged shard: "+s.name);
            auto parsed=readModelOpen(verify,tmpShardPath,pg);
            require(parsed.format=="SafeTensors"&&parsed.headerHash==s.headerHash,"Staged shard header differs: "+s.name);
            for(const auto&g:gaps){
                require(hashSegment(verify,g.offset,g.length,nullptr,nullptr,pg,"Verifying protected range in "+s.name)==g.sha
                        &&hashSegment(srcShard,g.offset,g.length,nullptr,nullptr,pg,"Comparing original protected range in "+s.name)==g.sha,
                        "Protected bytes failed independent readback in shard: "+s.name);
            }
            for(const auto&e:edits){
                require(hashSegment(verify,e.offset,e.size,&e.dstSpec,nullptr,pg,"Verifying staged edit in "+s.name)==e.expectedAfterSha,
                        "Modified range readback mismatch in shard: "+s.name);
            }
            shardOutSha=hashSegment(verify,0,s.bytes,nullptr,nullptr,pg,"Hashing verified modified shard "+s.name);
        }
        require(!QFileInfo::exists(stagedShardPath)&&tmpShard.rename(stagedShardPath),"Cannot place verified shard in staging dir: "+s.name);
        tmpShard.setAutoRemove(false);
        receipts.append(QJsonObject{{"name",s.name},{"modified",true},{"bytes",double(s.bytes)},{"sha256",shardOutSha},
                                    {"storage","copied-and-patched"},{"hardLinked",false}});
    }
    // Atomically write updated model.safetensors.index.json preserving exact weight_map and metadata.total_size.
    QJsonObject idxObj=object(origIndexRaw);
    QJsonObject meta=idxObj.value("metadata").toObject();
    meta["total_size"]=double(m.storageBytes);
    idxObj["metadata"]=meta;
    const QByteArray newIndexBytes=QJsonDocument(idxObj).toJson(QJsonDocument::Compact);
    const QString stagedIndexPath=QDir(stageDir.path()).filePath(dst.indexName);
    {
        QTemporaryFile tmpIdx(stageDir.path()+"/.weightlab-index-XXXXXX");
        require(tmpIdx.open()&&tmpIdx.write(newIndexBytes)==newIndexBytes.size()&&tmpIdx.flush(),"Cannot stage updated index JSON");
        tmpIdx.close();
        require(!QFileInfo::exists(stagedIndexPath)&&tmpIdx.rename(stagedIndexPath),"Cannot place updated index JSON");
        tmpIdx.setAutoRemove(false);
    }
    // Independent full sharded readback check before atomic directory commit.
    const Model verifiedSet=readShardedModel(stagedIndexPath,pg);
    require(verifiedSet.shards.size()==m.shards.size()&&verifiedSet.tensors.size()==m.tensors.size()&&verifiedSet.storageBytes==m.storageBytes,
            "Staged sharded checkpoint failed independent index readback");
    for(int si=0;si<m.shards.size();++si){
        require(verifiedSet.shards[si].name==m.shards[si].name
                &&verifiedSet.shards[si].bytes==m.shards[si].bytes
                &&verifiedSet.shards[si].headerHash==m.shards[si].headerHash,
                "Staged shard header hash mismatch after independent readback: "+m.shards[si].name);
    }
    // Recheck source index unchanged.
    {
        QFile idx(m.path);require(idx.open(QIODevice::ReadOnly)&&U64(idx.size())==m.indexBytes&&hashSegment(idx,0,m.indexBytes,nullptr,nullptr,pg,"Rechecking source index")==m.headerHash,
                                  "Source index changed during sharded staging");
    }
    report(pg,"Committing sharded checkpoint",1,1);
    require(!QFileInfo::exists(dst.dir)&&!QFileInfo(dst.dir).isSymLink(),"Destination directory appeared before commit; nothing overwritten");
    require(QDir().rename(stageDir.path(),dst.dir),"Cannot commit sharded checkpoint directory");
    stageDir.setAutoRemove(false);
    return {dst.dir,dst.indexPath,verifiedSet.headerHash,receipts};
}
}
