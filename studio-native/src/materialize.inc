// One new single-file copy. No external access, dtype conversion or lineage synthesis.
QJsonObject materializeSet(const Model&set,const QString&dest,const Progress&pg){
    require(!set.stale&&set.format=="SafeTensors set"&&!set.shards.isEmpty(),"Open a local SafeTensors index first");
    require(!dest.isEmpty()&&dest.endsWith(".safetensors",Qt::CaseInsensitive),"Choose a new .safetensors file");
    auto checkDest=[&]{QFileInfo d(dest);require(!d.exists()&&!d.isSymLink(),"Destination exists; no overwrite");};checkDest();
    require(set.shards.size()<=64&&set.tensors.size()<=65536&&set.fileBytes<=MaxPortable,"Materialization limit: 64 shards, 65,536 tensors and 4 GiB input");
    auto checkIndex=[&]{QFile i(set.path);require(i.open(QIODevice::ReadOnly)&&U64(i.size())==set.indexBytes&&hashSegment(i,0,set.indexBytes,nullptr,nullptr,pg,"Rechecking index")==set.headerHash,"Source index changed; reopen");};checkIndex();
    QJsonObject commonMeta;QMap<QString,int> names;QVector<QVector<int>> members(set.shards.size());
    for(int i=0;i<set.tensors.size();++i){const auto&t=set.tensors[i];require(!names.contains(t.name)&&t.shard>=0&&t.shard<members.size(),"Invalid sharded descriptor");names[t.name]=i;members[t.shard]<<i;}
    for(int i=0;i<set.shards.size();++i){
        const auto&p=set.shards[i];require(localShardPath(set.path,p.name)==p.path,"Shard path changed; reopen");
        QFile f(p.path);require(f.open(QIODevice::ReadOnly)&&U64(f.size())==p.bytes,"Shard unavailable or changed");auto h=exact(f,0,p.headerBytes);
        require(digest(h)==p.headerHash,"Source shard header changed");auto meta=object(h.mid(8)).value("__metadata__").toObject();
        require(!meta.contains("weightlab_parent_sha256"),"Cannot attest a shard-declared parent identity; materialization refused");
        require(!i||meta==commonMeta,"Shard metadata differs; not discarding or guessing metadata");commonMeta=meta;
        auto&v=members[i];std::sort(v.begin(),v.end(),[&](int a,int b){const auto&x=set.tensors[a];const auto&y=set.tensors[b];return x.offset!=y.offset?x.offset<y.offset:x.bytes<y.bytes;});
    }
    QJsonObject head;if(!commonMeta.isEmpty())head["__metadata__"]=commonMeta;
    QVector<U64> offsets(set.tensors.size());QVector<QString> hashes(set.tensors.size());U64 total=0;
    for(auto it=names.cbegin();it!=names.cend();++it){const int i=it.value();const auto&t=set.tensors[i];offsets[i]=total;total=add(total,t.bytes,"single-file offsets");
        head[t.name]=QJsonObject{{"dtype",t.dtype},{"shape",shapeJson(t.shape)},{"data_offsets",QJsonArray{double(offsets[i]),double(total)}}};}
    require(total==set.storageBytes,"Source storage size mismatch");auto header=QJsonDocument(head).toJson(QJsonDocument::Compact);header.append((8-header.size()%8)%8,' ');
    U64 base=8+U64(header.size());require(U64(header.size())<=MaxHeader&&base+total<=MaxPortable,"Canonical output exceeds 64 MiB header or 4 GiB size limit");
    QByteArray pre(8,'\0');qToLittleEndian<quint64>(header.size(),reinterpret_cast<uchar*>(pre.data()));
    QTemporaryFile out(QFileInfo(dest).absolutePath()+"/.weightlab-materialize-XXXXXX");require(out.open(),"Cannot create a private temporary file beside the destination");
    require(out.write(pre)==8&&out.write(header)==header.size()&&out.resize(qint64(base+total)),"Cannot initialize output; check available disk space");
    QVector<QString> partHashes;QJsonArray provenance;U64 copied=0;
    for(int si=0;si<members.size();++si){const auto&s=set.shards[si];QFile f(localShardPath(set.path,s.name));
        require(f.open(QIODevice::ReadOnly)&&U64(f.size())==s.bytes,"Cannot read full shard: "+s.name);
        auto h=exact(f,0,s.headerBytes);require(digest(h)==s.headerHash,"Shard header changed before copy");QCryptographicHash part(QCryptographicHash::Sha256);part.addData(h);
        for(int i:members[si]){const auto&t=set.tensors[i];require(U64(f.pos())==t.offset&&out.seek(qint64(base+offsets[i])),"Noncontiguous input or output seek failure");
            U64 rem=t.bytes;QCryptographicHash th(QCryptographicHash::Sha256);
            while(rem){report(pg,"Copying shard "+s.name,copied,total);auto b=f.read(qMin(rem,MiB));require(!b.isEmpty()&&out.write(b)==b.size(),"Cannot copy all tensor bytes");part.addData(b);th.addData(b);rem-=U64(b.size());copied+=U64(b.size());}
            hashes[i]=QString::fromLatin1(th.result().toHex());}
        require(U64(f.pos())==s.bytes&&U64(f.size())==s.bytes,"Shard size changed during copy");partHashes<<QString::fromLatin1(part.result().toHex());
        provenance.append(QJsonObject{{"name",s.name},{"bytes",QString::number(s.bytes)},{"sha256",partHashes.last()}});}
    require(copied==total&&out.flush(),"Output flush or length mismatch");auto stage=out.fileName();out.close();auto single=loadModel(stage,pg);
    require(single.format=="SafeTensors"&&single.shards.isEmpty()&&single.tensors.size()==set.tensors.size()&&single.storageBytes==total&&single.fileBytes==base+total,"Single-file readback failed");
    QFile checked(stage);require(checked.open(QIODevice::ReadOnly),"Cannot verify new file");U64 done=0;
    for(const auto&t:single.tensors){auto it=names.constFind(t.name);require(it!=names.cend(),"Unexpected output name");int i=it.value();auto&src=set.tensors[i];
        require(t.shape==src.shape&&t.dtype==src.dtype&&t.offset==base+offsets[i]&&t.bytes==src.bytes,"Readback shape, dtype or offset mismatch");
        auto progress=[&](const QString&,U64 n,U64){return !pg||pg("Checking all output payloads",done+n,total);};
        require(hashSegment(checked,t.offset,t.bytes,nullptr,nullptr,progress)==hashes[i],"Readback tensor payload differs: "+t.name);done+=t.bytes;}
    checked.close();auto finalSha=hashFile(stage,pg);
    for(int i=0;i<set.shards.size();++i){const auto&p=set.shards[i];report(pg,"Rechecking source shards",i,set.shards.size());
        require(localShardPath(set.path,p.name)==p.path&&hashFile(p.path,pg)==partHashes[i],"Source shard changed; no output committed: "+p.name);}
    checkIndex();report(pg,"Committing new single file",1,1);checkDest();require(out.rename(dest),"Cannot commit safely: "+out.errorString());out.setAutoRemove(false);
    return {{"schema","weightlab.materialized-set/1"},{"inputIndexSHA256",set.headerHash},{"sourceShards",provenance},{"output",QFileInfo(dest).fileName()},
        {"outputSHA256",finalSha},{"tensors",set.tensors.size()},{"payloadBytes",QString::number(total)},{"outputBytes",QString::number(base+total)},{"verified","Read back every tensor against source bytes. No publisher identity, basis or model quality inferred."}};
}
