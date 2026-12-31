QString verifyShardedSet(const QString&single,const QString&tmp){
    QDir td(tmp);const auto original=loadModel(single);const auto raw=readBytes(single);
    QJsonObject headers[2],map;QByteArray payload[2];QStringList files{"model-00001-of-00002.safetensors","model-00002-of-00002.safetensors"};
    for(int i=0;i<original.tensors.size();i++){
        auto t=original.tensors[i];int s=i%2,start=payload[s].size();QJsonArray dims;
        for(auto n:t.shape)dims.append(double(n));
        payload[s]+=raw.mid(int(t.offset),int(t.bytes));headers[s][t.name]=QJsonObject{{"dtype",t.dtype},{"shape",dims},{"data_offsets",QJsonArray{start,payload[s].size()}}};map[t.name]=files[s];
    }
    for(int i=0;i<2;i++){QByteArray h=QJsonDocument(headers[i]).toJson(QJsonDocument::Compact),pre(8,'\0');
        qToLittleEndian<quint64>(h.size(),reinterpret_cast<uchar*>(pre.data()));putNew(td.filePath(files[i]),pre+h+payload[i]);}
    auto emitIndex=[&](QString name,const QJsonObject&m,QJsonObject meta){
        QString p=td.filePath(name+".safetensors.index.json");putNew(p,QJsonDocument(QJsonObject{{"metadata",meta},{"weight_map",m}}).toJson(QJsonDocument::Compact));return p;};
    const QJsonObject meta{{"total_size",double(original.storageBytes)}};
    auto idx=emitIndex("model",map,meta);auto combined=loadModel(idx);
    assertTest(combined.shards.size()==2&&combined.format=="SafeTensors set"&&combined.storageBytes==original.storageBytes&&combined.tensors.size()==original.tensors.size(),"two shard totals match single checkpoint");
    assertTest(combined.roleCounts==original.roleCounts&&combined.layers.keys()==original.layers.keys(),"aggregated role/layer atlas matches single file");
    QMap<QString,int> by;for(int i=0;i<original.tensors.size();i++)by[original.tensors[i].name]=i;
    for(int i=0;i<combined.tensors.size();i++){const auto&t=combined.tensors[i];auto expected=original.tensors[by[t.name]];
        assertTest(combined.shards[t.shard].name==map[t.name].toString()&&t.shape==expected.shape&&t.bytes==expected.bytes&&sample(combined,i).values==sample(original,by[t.name]).values,
            "per-shard source, dtype geometry and bounded values match single-file oracle");}
    auto reject=[&](const QString&p){try{(void)loadModel(p);return false;}catch(const Error&){return true;}};
    auto wrong=map;wrong[original.tensors[0].name]=files[1];assertTest(reject(emitIndex("wrong-map",wrong,meta)),"misassigned tensor rejected");
    auto omit=map;omit.remove(original.tensors[0].name);assertTest(reject(emitIndex("incomplete-map",omit,meta)),"unindexed members rejected");
    auto missing=map;missing[original.tensors[0].name]="not-present.safetensors";assertTest(reject(emitIndex("missing-file",missing,meta)),"missing local member rejected");
    auto nested=map;nested[original.tensors[0].name]="subfolder/other.safetensors";assertTest(reject(emitIndex("nonlocal-map",nested,meta)),"external or nested basenames unsupported");
    assertTest(reject(emitIndex("wrong-total",map,QJsonObject{{"total_size",double(original.storageBytes+1)}})),"incorrect total rejected");
    QString mutableIndex=emitIndex("mutable",map,meta);auto changed=loadModel(mutableIndex);
    QFile replacement(mutableIndex);assertTest(replacement.open(QIODevice::Append)&&replacement.write(" ")==1,"change test index");replacement.close();
    bool fail=false;try{sample(changed,0);}catch(const Error&){fail=true;}assertTest(fail,"changed index cannot supply stale shard selection");
    return idx;
}
