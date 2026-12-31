// Profile-local identity is the *one published physical shard*, not OLMoE as a whole.
bool knownOlmoeShardCandidate(const Model&m){return m.format=="SafeTensors"&&m.fileBytes==OlmoeShardBytes&&m.headerHash==OlmoeHeader&&m.tensors.size()==875;}
namespace {
QJsonObject olmoeDeclaredMap(const QString&indexPath,const QString&configPath){
    auto readPin=[&](const QString&p,const QString&sha,qint64 size){QFile f(p);require(f.open(QIODevice::ReadOnly)&&f.size()==size,"Pinned OLMoE metadata size or file unavailable");auto bytes=f.readAll();require(bytes.size()==size&&digest(bytes)==sha,"OLMoE index/config does not match the pinned publisher revision");return object(bytes);};
    auto index=readPin(indexPath,OlmoeIndex,287214)["weight_map"].toObject();auto c=readPin(configPath,OlmoeConfig,759);
    require(c["model_type"]=="olmoe"&&c["hidden_act"]=="silu"&&c["hidden_size"]==2048&&c["intermediate_size"]==1024&&c["num_experts"]==64&&c["num_experts_per_tok"]==8&&c["num_hidden_layers"]==16&&c["norm_topk_prob"].isBool()&&!c["norm_topk_prob"].toBool(),"Unsupported source operator or routing contract");
    return index;
}
void matchOlmoePhysicalIndex(const QJsonObject&index,const Model&m){
    QSet<QString> declared;for(auto it=index.begin();it!=index.end();++it)if(it.value().toString()==OlmoeFile)declared.insert(it.key());
    require(declared.size()==m.tensors.size(),"Pinned index and shard descriptor count disagree");for(const auto&t:m.tensors)require(declared.remove(t.name),"Pinned index and physical descriptor disagree: "+t.name);require(declared.isEmpty(),"Missing official shard member");
}
}
QJsonObject exportOlmoeShard(const QString&indexPath,const QString&configPath,const QString&shardPath,int layer,int slot,const QString&out,const Progress&pg){
    require(layer>=12&&layer<=15&&slot>=0&&slot<64,"Only complete OLMoE layers 12–15 and experts 0–63 in the published third shard are supported");
    QFileInfo output(out);require(out.endsWith(".moex",Qt::CaseInsensitive)&&!output.exists()&&!output.isSymLink(),"Choose a new unused .moex output");
    const auto index=olmoeDeclaredMap(indexPath,configPath);
    auto m=loadModel(shardPath,pg);require(knownOlmoeShardCandidate(m),"Not the pinned OLMoE third shard header; the first two shards are not used");
    matchOlmoePhysicalIndex(index,m);
    QJsonArray ids;for(int i=0;i<64;++i)ids<<i;
    auto b=parseBinding({{"schema","weightlab.binding/2"},{"profile",ArchiveOnlyProfile},{"checkpoint",QString("allenai/OLMoE-1B-7B-0924/")+OlmoeFile},{"revision",OlmoeRevision},{"sha256",OlmoeShard},
        {"basisSha256",digest(QByteArray("weightlab.pinned-export-only-shard/1:")+OlmoeShard)},{"layer",layer},{"expertIds",ids},{"topK",8},{"hidden",2048},{"intermediate",1024},{"precision","BF16"},{"layout","split"},{"router","softmax-topk-no-renorm"}});
    const auto projections=boundSlot(m,b,slot);QJsonArray ranges;
    for(const auto&p:projections)ranges<<QJsonObject{{"role",p.role},{"storedTensor",p.storedName},{"dtype",p.dtype},{"shape",shapeJson(p.shape)},{"absoluteStart",QString::number(p.offset)},{"endExclusive",QString::number(p.offset+p.size)},{"bytes",QString::number(p.size)}};
    const QString routerName=QString("model.layers.%1.mlp.gate.weight").arg(layer);auto rt=std::find_if(m.tensors.cbegin(),m.tensors.cend(),[&](const Tensor&t){return t.name==routerName;});require(rt!=m.tensors.cend()&&rt->dtype=="BF16"&&rt->shape==QVector<U64>{64,2048}&&rt->bytes==262144,"Invalid pinned router matrix");
    static const QStringList pins{"f88787d1dc7e56be0ea8b20a50230108ddbdd9f18d7315525956bf250e8f41e4","741257b44da83c83efdc95beebc249618fab75a21532192afcf5f10916f853d1","d1ea86e17ede8dca38c99e4d33e804d76a4b701c834e143eec5ad14468f3afea","fc80aa677c3fd916a0f05045314fd1b727575c1228482607ce6c25d37b4f2a41"};
    QFile handle(shardPath);require(handle.open(QIODevice::ReadOnly),readError(shardPath));const auto routerBytes=exact(handle,rt->offset,rt->bytes);handle.close();require(digest(routerBytes)==pins[layer-12],"Source router changed from recorded publisher bytes");QJsonArray control;
    for(int test=0;test<3;test++){QVector<double> logits(64,0.),prob(64);QVector<int> rank;for(int i=0;i<64;i++){
        const auto*store=reinterpret_cast<const uchar*>(routerBytes.constData())+i*4096;for(int j=0;j<2048;j++){const double x=test==0?0.:test==1?(j==0?1.:0.):double((j*7+3)%17-8)/8.;logits[i]+=decode(store+j*2,"BF16")*x;}rank<<i;}
        const double peak=*std::max_element(logits.cbegin(),logits.cend());double total=0.;for(int i=0;i<64;i++){prob[i]=std::exp(logits[i]-peak);total+=prob[i];}std::stable_sort(rank.begin(),rank.end(),[&](int a,int b){return logits[a]>logits[b];});double mass=0.;QJsonArray chosen;for(int i=0;i<8;i++){int k=rank[i];double w=prob[k]/total;mass+=w;chosen<<QJsonObject{{"slot",k},{"logit",logits[k]},{"weight",w}};}
        control<<QJsonObject{{"vector",QStringList{"zero","first-coordinate","centered-periodic"}[test]},{"selected",chosen},{"selectedMass",mass},{"tieAtEight",logits[rank[7]]==logits[rank[8]]}};}
    // Existing writer hashes the complete shard on the same handle that it reads
    // for the three projected ranges; no extra whole-file read or cache shortcut.
    auto result=exportExpertMoex(m,b,slot,out,pg);
    return {{"schema","weightlab.olmoe-shard-export/1"},{"publisher","allenai/OLMoE-1B-7B-0924"},{"revision",OlmoeRevision},{"indexSHA256",OlmoeIndex},{"configSHA256",OlmoeConfig},{"sourceShard",OlmoeFile},
        {"verifiedFullShardSHA256",OlmoeShard},{"verifiedShardBytes",QString::number(OlmoeShardBytes)},{"completeCheckpointVerified",false},{"sourceShardOrdinal",3},{"sourceShardCount",3},{"indexedShardDescriptors",m.tensors.size()},
        {"layer",layer},{"slot",slot},{"hidden",2048},{"intermediate",1024},{"experts",64},{"sourceTopK",8},{"renormalizeSelectedTopK",false},{"ranges",ranges},{"profile",ArchiveOnlyProfile},{"routerDiagnostic",QJsonObject{{"storedTensor",routerName},{"absoluteStart",QString::number(rt->offset)},{"storedSHA256",pins[layer-12]},{"controls",control},{"scope","Three explicit synthetic hidden vectors (zero, x[0]=1, or x[j]=((7*j+3)%17-8)/8). Full 64-way softmax then top eight without renormalization, scalar binary64. Ties are ordered by ascending slot only for the diagnostic; not a token trace or a runtime tie guarantee."}}},
        {"outputFile",QFileInfo(out).fileName()},{"outputSHA256",result.fileHash},{"manifestSHA256",result.manifestHash},{"verifiedArchiveBytes",QString::number(result.bytes)},{"canStage",false},{"training",false},{"quality","not evaluated"}};
}
