// A fixed virtual score offset is not a new trained router and is not staged to disk.
QJsonObject studyGraniteRouterBias(const QString&index,const QString&archive,const QVector<int>&ids,double offset,bool include,const Progress&pg){
    require(ids.size()>=2&&ids.size()<=4,"Provide two through four literal IDs");for(int i:ids)require(i>=0&&i<49152,"ID outside pinned vocabulary");
    require(std::isfinite(offset)&&std::abs(offset)<=8,"Fixed offset must be finite and within eight score units");
    const auto donor=captureRoutedDonor(archive,pg);const auto src=pinScoreSource(index,pg);QJsonArray intervention;
    const auto runs=forwardArms(src,ids,true,pg,{TokenArm::Original,TokenArm::Identity,TokenArm::Instruct,TokenArm::InstructBiased},&donor,offset,&intervention);
    require(runs.size()==4&&intervention.size()==ids.size()-1,"Incomplete four-run study");
    require(runs[0]==runs[1],"Copied identity condition differs: study withheld");if(offset==0)require(runs[2]==runs[3],"Zero-offset donor changed: study withheld");
    const auto names=QStringList{"original","copied-identity","natural-donor","fixed-offset-donor"};QJsonArray arms,positions,tokenJson;
    for(int id:ids)tokenJson<<id;
    for(int i=0;i<4;i++){auto scores=runs[i]["scores"].toArray();if(!include)for(int t=0;t<scores.size();t++){auto o=scores[t].toObject();o.remove("logits");scores[t]=o;}
        arms<<QJsonObject{{"arm",names[i]},{"scores",scores},{"meanNLL",runs[i]["meanNLL"]},{"layerTrace",runs[i]["layerTrace"]}};
    }
    bool prefix=false;for(int t=0;t<intervention.size();t++){auto row=intervention[t].toObject();prefix=prefix||row["mixtureChanged"].toBool();
        auto natural=runs[2]["scores"].toArray()[t].toObject(),altered=runs[3]["scores"].toArray()[t].toObject(),base=runs[0]["scores"].toArray()[t].toObject();
        auto logits=altered["logits"].toArray(),prev=natural["logits"].toArray();require(prev.size()==49152&&logits.size()==49152,"Incomplete vocabulary baseline");
        if(!prefix)require(prev==logits,"Unchanged mixture prefix changed outputs: study withheld");
        double peak=0,sum=0;for(int i=0;i<logits.size();i++){double d=logits[i].toDouble()-prev[i].toDouble();peak=qMax(peak,std::abs(d));sum+=d*d;}
        row["inputId"]=ids[t];row["targetId"]=ids[t+1];row["mixtureChangedInPrefix"]=prefix;
        row["naturalDonorMinusOriginalNLL"]=natural["nll"].toDouble()-base["nll"].toDouble();
        row["fixedOffsetMinusNaturalDonorNLL"]=altered["nll"].toDouble()-natural["nll"].toDouble();
        row["fixedOffsetMinusOriginalNLL"]=altered["nll"].toDouble()-base["nll"].toDouble();
        row["maxAbsVocabularyShiftVersusNaturalDonor"]=peak;row["rmsVocabularyShiftVersusNaturalDonor"]=std::sqrt(sum/49152);positions<<row;
    }
    return {{"schema","weightlab.granite-fixed-router-study/1"},{"tokenIds",tokenJson},{"layer",0},{"slot",0},{"fixedOffset",offset},{"identityRecomputed",true},
        {"zeroOffsetControl",offset==0},{"baseIndexSHA256",routedIndexHash},{"baseShardSHA256",QJsonArray::fromStringList(src.shardHashes)},{"donorArchiveSHA256",donor.sha},
        {"positions",positions},{"arms",arms},{"routerWritten",false},{"trainingPerformed",false},
        {"scope","Fixed caller-supplied score offset for layer 0 expert 0, applied before top-eight and softmax on the pinned canonical donor condition only. Every downstream layer runs independently. No learned acceptance, router rewrite, automatic calibration, holdout evaluation or broad quality claim."}};
}
