// Scoped encoder/decoder block ordinals must not collide with the existing
// decoder-only numeric layer model. IDs below -1 are private navigation keys;
// public block numbers and scope labels are always preserved separately.
QString Model::groupLabel(int key)const{
    const auto it=scopedLabels.constFind(key);if(it!=scopedLabels.cend())return it.value();
    return key<0?"Other / auxiliary":QString("Layer %1").arg(key,2,10,QChar('0'));
}
void Model::index(){
    layers.clear();layerStats.clear();roleCounts.clear();scopedLabels.clear();storageBytes=elements=0;
    QMap<QPair<int,int>,int> branches;
    for(const auto&t:tensors)if(t.scope=="Encoder block"||t.scope=="Decoder block")
        branches.insert({t.scope=="Encoder block"?0:1,t.layer},0);
    // The entire model is limited to 500k descriptors, so this range never
    // reaches -1 or collides with any valid nonnegative language block ordinal.
    int next=std::numeric_limits<int>::min()+1;
    for(auto it=branches.begin();it!=branches.end();++it){
        it.value()=next;scopedLabels[next++]=QString("%1 block %2").arg(it.key().first?"Decoder":"Encoder").arg(it.key().second,2,10,QChar('0'));
    }
    for(int i=0;i<tensors.size();++i){auto&t=tensors[i];
        if(!branches.isEmpty()&&(t.name=="shared.weight"||t.name=="encoder.embed_tokens.weight"||t.name=="decoder.embed_tokens.weight")){t.role="Embedding";t.roleEvidence="Shared/side token-table name in an explicitly scoped encoder/decoder model";}
        t.group=t.scope=="Encoder block"?branches.value({0,t.layer}):t.scope=="Decoder block"?branches.value({1,t.layer}):t.layer;
        layers[t.group].append(i);auto&g=layerStats[t.group];g.bytes=add(g.bytes,t.bytes,"layer bytes");g.elements=add(g.elements,t.elements,"layer elements");
        g.roleBytes[t.role]=add(g.roleBytes[t.role],t.bytes,"role bytes");g.roleCounts[t.role]++;roleCounts[t.role]++;
        storageBytes=add(storageBytes,t.bytes,"storage");elements=add(elements,t.elements,"elements");}
}
