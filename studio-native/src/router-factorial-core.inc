// Contrast the operative expert at a *matched* router policy. This function never stages weights.
namespace {
QJsonObject routerFactorialReceipt(const ScoreSource&src,const CapturedForeignTrial&donor,const QVector<int>&ids,double offset,
    QVector<QJsonObject> natural,QVector<QJsonObject> biased,const QJsonArray&naturalMix,const QJsonArray&biasedMix,const QJsonArray&audit,bool full){
    const int T=ids.size()-1;require(natural.size()==4&&biased.size()==3&&natural[0]==natural[1]&&audit.size()==T&&naturalMix.size()==T&&biasedMix.size()==T,"Incomplete factorial runs, identity, or position evidence");
    QVector<QJsonObject> all=natural;all+=biased;const QStringList arms{"original","identity","even-natural","odd-natural","original-offset","even-offset","odd-offset"};
    QJsonArray positions,outArms,tokens;for(int id:ids)tokens<<id;bool natSeen=false,biasedSeen=false,policySeen=false;
    for(int t=0;t<T;t++){const auto nm=naturalMix[t].toObject(),bm=biasedMix[t].toObject(),ev=audit[t].toObject();require(nm["slots"]==ev["naturalTop8"]&&nm["weights"]==ev["naturalWeights"]&&bm["slots"]==ev["adjustedTop8"]&&bm["weights"]==ev["adjustedWeights"],"Independent receiver routing policies did not replay exactly");
        natSeen|=nm["selected"].toBool();biasedSeen|=bm["selected"].toBool();policySeen|=ev["mixtureChanged"].toBool();QJsonArray scores;for(const auto&r:all)scores<<r["scores"].toArray()[t];auto nll=[&](int k){return scores[k].toObject()["nll"].toDouble();};
        auto equalAt=[&](int a,int b){if(scores[a]!=scores[b])return false;const auto x=all[a]["layerTrace"].toArray(),y=all[b]["layerTrace"].toArray();if(x.size()!=24||y.size()!=24)return false;for(int l=0;l<24;l++)if(x[l].toObject()["positions"].toArray()[t]!=y[l].toObject()["positions"].toArray()[t])return false;return true;};
        require(natSeen||(equalAt(0,2)&&equalAt(0,3)),"Unexpected natural-policy effect without an exposed prefix");
        require(biasedSeen||(equalAt(4,5)&&equalAt(4,6)),"Unexpected offset-policy donor effect without an exposed prefix");
        require(policySeen||(equalAt(0,4)&&equalAt(2,5)&&equalAt(3,6)),"A change preceded the first policy mixture intervention");
        if(offset==0)require(equalAt(0,4)&&equalAt(2,5)&&equalAt(3,6),"Zero offset must preserve all full score/route rows");
        auto contrast=[&](int a,int b){auto x=scores[a].toObject()["logits"].toArray(),y=scores[b].toObject()["logits"].toArray();require(x.size()==49152&&y.size()==49152,"Missing whole-vocabulary comparison");double peak=0;for(int j=0;j<x.size();j++)peak=qMax(peak,std::abs(x[j].toDouble()-y[j].toDouble()));return QJsonObject{{"deltaNLL",nll(a)-nll(b)},{"maxAbsLogitShift",peak}};};
        QJsonObject p{{"position",t},{"inputId",ids[t]},{"targetId",ids[t+1]},{"router",ev},{"naturalExposureInPrefix",natSeen},{"offsetExposureInPrefix",biasedSeen},{"policyChangedInPrefix",policySeen},{"routerOnly",contrast(4,0)}};
        for(int a:{0,1}){auto n=contrast(2+a,0),b=contrast(5+a,4);p[a?"odd":"even"]=QJsonObject{{"foreignAtNaturalRouter",n},{"foreignAtOffsetRouter",b},{"totalVsNaturalOriginal",contrast(5+a,0)},{"differenceInDifferencesNLL",b["deltaNLL"].toDouble()-n["deltaNLL"].toDouble()}};}positions<<p;
    }
    for(int k=0;k<all.size();k++){auto r=all[k];QJsonArray scores;for(auto v:r["scores"].toArray()){auto s=v.toObject();if(!full)s.remove("logits");scores<<s;}outArms<<QJsonObject{{"arm",arms[k]},{"meanNLL",r["meanNLL"]},{"scores",scores},{"layerTrace",r["layerTrace"]}};}
    return {{"schema","weightlab.foreign-router-factorial/1"},{"source",donor.origin},{"maps",QJsonArray{donor.evenMap,donor.oddMap}},{"receiverIndexSHA256",routedIndexHash},{"receiverShardSHA256",QJsonArray::fromStringList(src.shardHashes)},{"tokenIds",tokens},{"fixedL0Slot0ScoreOffset",offset},{"positions",positions},{"arms",outArms},{"identityRecomputed",true},{"allUnexposedControlsExact",true},{"training",false},{"canStage",false},{"scope","Seven explicit teacher-forced conditions on one pinned receiver and donor. Bias changes a routing score, not expert weights. Signed NLL effects are for these targets, not a learned alignment, useful skill or durable checkpoint."}};
}
}
QJsonObject studyRouterFactorial(const QString&index,const QString&source,const QVector<int>&ids,double offset,bool full,const Progress&pg){
    require(ids.size()>=2&&ids.size()<=4&&std::isfinite(offset)&&std::abs(offset)<=8,"Use 2–4 token IDs and a finite score offset in [-8,8]");for(int id:ids)require(id>=0&&id<49152,"Token ID outside exact receiver vocabulary");
    const auto donor=captureForeignTrial(source,pg);const auto src=pinScoreSource(index,pg);QVector<QJsonArray> natural,adjusted,audit;auto progress=[&](QString phase){return pg?Progress([&,phase](const QString&k,U64 a,U64 b){return pg(phase+" · "+k,a,b);}):Progress{};};
    auto first=forwardGroups(src,{ids},true,progress("Natural router"),{TokenArm::Original,TokenArm::Identity,TokenArm::ProjectedEven,TokenArm::ProjectedOdd},nullptr,0,nullptr,&donor.weights,&natural);
    auto second=forwardGroups(src,{ids},true,progress("Fixed-offset router"),{TokenArm::Original,TokenArm::ProjectedEven,TokenArm::ProjectedOdd},nullptr,offset,nullptr,&donor.weights,&adjusted,&audit);
    return routerFactorialReceipt(src,donor,ids,offset,std::move(first),std::move(second),natural[0],adjusted[0],audit[0],full);
}
