// A deliberately fixed, read-only 4-arm study. Never stage a foreign checkpoint.
QJsonObject contrastGraniteTokens(const QString&index,const QString&archive,const QVector<int>&ids,bool include,const Progress&pg){
    require(ids.size()>=2&&ids.size()<=4,"Provide two through four IDs for up to three known targets");for(int id:ids)require(id>=0&&id<49152,"ID outside pinned vocabulary");
    const auto donor=captureRoutedDonor(archive,pg);const auto src=pinScoreSource(index,pg);
    const QStringList names{"original","identity","sibling","instruct"};const TokenArm arms[]{TokenArm::Original,TokenArm::Identity,TokenArm::Sibling,TokenArm::Instruct};
    QJsonArray receipts;QJsonObject baseline;bool identity=false;int changedPrefix=-1;
    for(int k=0;k<4;k++){
        auto reportForArm=[&](const QString&desc,U64 done,U64 total){return !pg||pg(QString("%1 / 4 · %2 · %3").arg(k+1).arg(names[k],desc),done,total);};
        auto result=forwardScore(src,ids,true,reportForArm,arms[k],&donor);const auto trace=result["layerTrace"].toArray();auto scored=result["scores"].toArray();const auto t0=trace[0].toObject()["positions"].toArray();
        if(k==0){baseline=result;for(int p=0;p<t0.size();p++)if(t0[p].toObject()["slots"].toArray().contains(0)){changedPrefix=p;break;}}
        if(k==1){identity=scored==baseline["scores"].toArray()&&trace==baseline["layerTrace"].toArray();require(identity,"Repeated identity branch disagreed: comparison withheld");}
        QJsonArray measures,rows;const auto original=baseline["scores"].toArray();for(int p=0;p<scored.size();p++){auto s=scored[p].toObject(),ref=original[p].toObject();const bool exposed=changedPrefix>=0&&p>=changedPrefix;const auto v=s["logits"].toArray(),rv=ref["logits"].toArray();require(v.size()==49152&&rv.size()==49152,"Incomplete vocabulary comparison");double sum=0,peak=0;for(int j=0;j<v.size();j++){double d=v[j].toDouble()-rv[j].toDouble();sum+=d*d;peak=qMax(peak,std::abs(d));}if(!exposed)require(v==rv,"Unexposed causal prefix changed: comparison withheld");
            measures<<QJsonObject{{"position",p},{"targetId",ids[p+1]},{"l0TargetSelectedHere",t0[p].toObject()["slots"].toArray().contains(0)},{"l0TargetSelectedInPrefix",exposed},{"deltaNLL",s["nll"].toDouble()-ref["nll"].toDouble()},{"deltaTargetLogit",s["targetLogit"].toDouble()-ref["targetLogit"].toDouble()},{"maxAbsVocabularyShift",peak},{"rmsVocabularyShift",std::sqrt(sum/v.size())}};
            if(!include)s.remove("logits");
            rows<<s;
        }
        receipts<<QJsonObject{{"arm",names[k]},{"meanNLL",result["meanNLL"]},{"deltaMeanNLL",result["meanNLL"].toDouble()-baseline["meanNLL"].toDouble()},{"scores",rows},{"positions",measures},{"layerTrace",trace}};
    }
    QJsonArray tokens;for(int n:ids)tokens<<n;
    return {{"schema","weightlab.granite-token-condition-study/1"},{"tokenIds",tokens},{"decoderLayers",24},{"vocabulary",49152},{"baseIndexSHA256",routedIndexHash},{"baseShardSHA256",QJsonArray::fromStringList(src.shardHashes)},{"donorArchiveSHA256",donor.sha},{"targetLayer",0},{"targetSlot",0},{"siblingSlot",1},{"identityRecomputed",identity},{"firstLayer0TargetPosition",changedPrefix<0?QJsonValue(QJsonValue::Null):QJsonValue(changedPrefix)},{"arms",receipts},{"scope","Four newly computed 24-block forward conditions on the caller's one to three explicit next-token targets. Only layer 0 slot 0 computation may use a copied original, Base sibling 1, or canonical Instruct expert 0. Every downstream hidden state, causal attention and router is recomputed. Positive delta NLL means worse on that target; no holdout, generation, checkpoint edit, training or general capability claim."}};
}
