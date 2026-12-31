// Explicit cross-family trial: no learned transform, checkpoint write, router edit or use of archived source routing in the receiver.
namespace {
struct CapturedForeignTrial{QJsonObject origin,evenMap,oddMap;TrialProjectionPair weights;};
CapturedForeignTrial captureForeignTrial(const QString&source,const Progress&pg){
    const auto donor=captureCoordinateExpert(source,{},pg);require(donor.sha=="30d5b32151a81908bdd5bf84fbb307cd5b4e2b418c890b65c71bd9745a7bf794"&&donor.origin["declaredSourceSHA256"]==OlmoeShard&&donor.origin["archiveProfile"]==ArchiveOnlyProfile&&donor.origin["layer"]==12&&donor.origin["slot"]==0&&donor.h==2048&&donor.f==1024&&donor.dtype=="BF16","Requires the exact independently source-verified OLMoE L12/E0 archived from complete official shard 03; do not repin or substitute other archive declarations");
    TrialProjectionPair foreign{coordinateBank(donor,1024,512,0,pg),coordinateBank(donor,1024,512,1,pg)};
    return {donor.origin,coordinateContract(foreign.even,0),coordinateContract(foreign.odd,1),std::move(foreign)};
}
QJsonObject foreignTrialReceipt(const ScoreSource&src,const CapturedForeignTrial&donor,const QVector<int>&ids,const QVector<QJsonObject>&runs,const QJsonArray&mixtures,bool include,bool wrapper=false){
    require(runs.size()==4&&runs[0]==runs[1]&&mixtures.size()==ids.size()-1,"Identity or receiver mixture control failed; results withheld");
    QStringList names=wrapper?QStringList{"original","identity","prefix-wrapper","spread-wrapper"}:QStringList{"original","identity","even-crop","odd-crop"};QJsonArray receipts,tokens;for(int id:ids)tokens<<id;
    const auto base=runs[0]["scores"].toArray(),baseTrace=runs[0]["layerTrace"].toArray();int earliest=-1;for(int t=0;t<mixtures.size();t++)if(mixtures[t].toObject()["selected"].toBool()){earliest=t;break;}
    for(int k=0;k<4;k++){auto scores=runs[k]["scores"].toArray(),trace=runs[k]["layerTrace"].toArray();QJsonArray audit;
        require(scores.size()==ids.size()-1&&trace.size()==24,"Incomplete full receiver run");
        for(int t=0;t<scores.size();t++){auto s=scores[t].toObject(),b=base[t].toObject();auto a=s["logits"].toArray(),original=b["logits"].toArray();require(a.size()==49152&&original.size()==49152,"Incomplete vocabulary");
            auto mixture=mixtures[t].toObject();bool exposed=earliest>=0&&t>=earliest;double ss=0,mx=0;for(int j=0;j<a.size();j++){double z=a[j].toDouble()-original[j].toDouble();mx=qMax(mx,std::abs(z));ss+=z*z;}
            int changedSlots=0;for(int layer=0;layer<24;layer++){auto p=trace[layer].toObject()["positions"].toArray()[t].toObject(),ref=baseTrace[layer].toObject()["positions"].toArray()[t].toObject();if(p["slots"]!=ref["slots"])++changedSlots;
                require(exposed||p==ref,"Unexposed position changed route or residual statistic; results withheld");}
            require(exposed||s==b,"Unexposed causal prefix changed receiver distribution; results withheld");
            audit<<QJsonObject{{"position",t},{"targetId",ids[t+1]},{"l0TargetSelectedHere",mixture["selected"]},{"l0TargetSelectedInPrefix",exposed},{"selectedReceiverWeight",mixture["selectedWeight"]},{"rankedRouteChangedLayers",changedSlots},{"deltaNLL",s["nll"].toDouble()-b["nll"].toDouble()},{"deltaTargetLogit",s["targetLogit"].toDouble()-b["targetLogit"].toDouble()},{"maxAbsVocabularyShift",mx},{"rmsVocabularyShift",std::sqrt(ss/a.size())}};
            if(!include){s.remove("logits");}scores[t]=s;
        }
        receipts<<QJsonObject{{"arm",names[k]},{"scores",scores},{"positions",audit},{"meanNLL",runs[k]["meanNLL"]},{"deltaMeanNLL",runs[k]["meanNLL"].toDouble()-runs[0]["meanNLL"].toDouble()},{"layerTrace",trace}};
    }
    return {{"schema",wrapper?"weightlab.kimi-wrapper-receiver-trial/1":"weightlab.foreign-coordinate-token-trial/1"},{"source",donor.origin},{"maps",QJsonArray{donor.evenMap,donor.oddMap}},{"mapOrder",wrapper?QJsonArray{"prefix-wrapper","spread-wrapper"}:QJsonArray{"even-crop","odd-crop"}},{"tokenIds",tokens},{"decoderLayers",24},{"vocabulary",49152},{"targetLayer",0},{"targetSlot",0},{"baseIndexSHA256",routedIndexHash},{"baseShardSHA256",QJsonArray::fromStringList(src.shardHashes)},{"baseConfigSHA256","25af0a4e4e85b781fa22c7cab240cda31714254a9d3d0f2f67e079693e1dd614"},{"identityRecomputed",true},{"receiverWeightsUnchanged",true},{"training",false},{"canStage",false},{"hiddenBasisCorrespondence","unknown; maps prespecified by coordinate index only"},{"firstLayer0TargetPosition",earliest<0?QJsonValue(QJsonValue::Null):QJsonValue(earliest)},{"receiverLayer0Mixtures",mixtures},{"arms",receipts},{"scope",wrapper?"Pinned Granite receiver counterfactual with two authenticated full-latent Kimi external wrappers. Original Granite router and mixture weights unchanged; the hypothetical slot output is unit-mix Kimi math, not original Kimi aggregate routing, normal SwiGLU, shared basis or skill. Independent original and identity; no training, checkpoint writes, dose search or quality claim.":"Read-only counterfactual teacher-forced scoring on 1–3 literal next-token targets. Original router at the receiver decides whether the replacement runs. Even/odd choose different halves of source hidden axes, both keep the first 512 of 1024 source FFN channels. Donor routing is not transplanted. Higher delta NLL is worse for this target; no checkpoint write, fitted basis, general skill, or quality result."}};
}
}
QJsonObject studyForeignTokens(const QString&index,const QString&source,const QVector<int>&ids,bool include,const Progress&pg){
    require(ids.size()>=2&&ids.size()<=4,"Provide two through four literal Granite IDs");for(int id:ids)require(id>=0&&id<49152,"Literal ID outside the receiver vocabulary");
    const auto donor=captureForeignTrial(source,pg);const auto src=pinScoreSource(index,pg);QJsonArray mixes;
    const auto runs=forwardArms(src,ids,true,pg,{TokenArm::Original,TokenArm::Identity,TokenArm::ProjectedEven,TokenArm::ProjectedOdd},nullptr,0,nullptr,&donor.weights,&mixes);
    return foreignTrialReceipt(src,donor,ids,runs,mixes,include);
}
