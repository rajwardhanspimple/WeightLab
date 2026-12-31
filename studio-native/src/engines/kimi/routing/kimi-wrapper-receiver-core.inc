namespace {
CapturedForeignTrial captureKimiReceiverPair(const QString&prefix,const QString&spread,const QString&capsule,const QString&sourceIndex,const QString&config,const QString&header,const QString&adapters,const Progress&pg){
    auto pin=[&](const QString&path,const QString&kind){
        auto replay=verifyKimiWrapper(path,capsule,sourceIndex,config,header,adapters,pg);require(replay["externalWidth"]==1024&&replay["manifest"].toObject()["map"].toObject()["kind"]==kind&&replay["localOriginalAdapterReplay"]==true,"Requires replayed H1024 wrapper with the prespecified map");
        auto copy=std::make_shared<WrapperCapture>(captureKimiWrapper(path,replay["manifestSHA256"].toString(),pg));require(copy->fileSHA==replay["fileSHA256"].toString(),"Wrapper changed after authenticated original replay");return std::make_pair(copy,replay);
    };
    const auto a=pin(prefix,"prefix"),b=pin(spread,"uniform-floor-spread");require(a.first->fileSHA!=b.first->fileSHA&&a.first->model.archiveManifest["source"]==b.first->model.archiveManifest["source"],"Expected different fixed maps of the same authenticated parents");
    auto op=[](std::shared_ptr<WrapperCapture> c){return ForeignResponse([c](const QVector<double>&x,const Progress&p){auto d=kimiAdapterProduct(c->down,x,"Full source wrapper · external down",p);auto y=fullBudgetLatent(c->expert,d,p,"Full source wrapper · all SiTU channels");auto norm=kimiPostMixNorm(c->norm,y,1e-5);return kimiAdapterProduct(c->up,norm.first,"Full source wrapper · external up",p);});};
    CapturedForeignTrial donor;donor.weights.prefixWrapper=op(a.first);donor.weights.spreadWrapper=op(b.first);
    donor.origin=QJsonObject{{"kind","authenticated-original-v5-parent-replay"},{"prefixFileSHA256",a.first->fileSHA},{"spreadFileSHA256",b.first->fileSHA},{"source",a.first->model.archiveManifest["source"]},{"bothOriginalAdapterReplaysMatched",true},{"externalWidth",1024},{"latentWidth",3584},{"intermediateWidth",3072},{"sourceOperator","Unit-mixture isolated full SiTU, original post-output RMSNorm. Receiver mixes after this hypothetical normalized slot output, NOT the original Kimi multi-expert aggregate-before-norm model."}};
    donor.evenMap=QJsonObject{{"kind","prefix-wrapper"},{"wrapperFileSHA256",a.first->fileSHA},{"map",a.first->model.archiveManifest["map"]},{"manifestSHA256",a.first->model.manifestHash}};donor.oddMap=QJsonObject{{"kind","spread-wrapper"},{"wrapperFileSHA256",b.first->fileSHA},{"map",b.first->model.archiveManifest["map"]},{"manifestSHA256",b.first->model.manifestHash}};
    return donor;
}
}
QJsonObject studyKimiWrapperReceiver(const QString&index,const QString&prefix,const QString&spread,const QString&capsule,const QString&sourceIndex,const QString&config,const QString&header,const QString&adapters,const QVector<int>&ids,bool include,const Progress&pg){
    require(ids.size()>=2&&ids.size()<=4,"Provide two through four literal Granite IDs");for(int id:ids)require(id>=0&&id<49152,"Literal ID outside receiver vocabulary");
    const auto donor=captureKimiReceiverPair(prefix,spread,capsule,sourceIndex,config,header,adapters,pg);const auto src=pinScoreSource(index,pg);QJsonArray mixes;const auto runs=forwardArms(src,ids,true,pg,{TokenArm::Original,TokenArm::Identity,TokenArm::WrapperPrefix,TokenArm::WrapperSpread},nullptr,0,nullptr,&donor.weights,&mixes);
    return foreignTrialReceipt(src,donor,ids,runs,mixes,include,true);
}

QJsonObject studyKimiWrapperFactorial(const QString&index,const QString&prefix,const QString&spread,const QString&capsule,const QString&sourceIndex,const QString&config,const QString&header,const QString&adapters,const QVector<int>&ids,double offset,bool full,const Progress&pg){
    require(ids.size()>=2&&ids.size()<=4&&std::isfinite(offset)&&std::abs(offset)<=8,"Use 2–4 token IDs and a finite score offset in [-8,8]");for(int id:ids)require(id>=0&&id<49152,"Token ID outside exact receiver vocabulary");
    const auto donor=captureKimiReceiverPair(prefix,spread,capsule,sourceIndex,config,header,adapters,pg);const auto src=pinScoreSource(index,pg);QVector<QJsonArray> natural,adjusted,audit;auto progress=[&](QString phase){return pg?Progress([&,phase](const QString&k,U64 a,U64 b){return pg(phase+" · "+k,a,b);}):Progress{};};
    auto first=forwardGroups(src,{ids},true,progress("Natural router"),{TokenArm::Original,TokenArm::Identity,TokenArm::WrapperPrefix,TokenArm::WrapperSpread},nullptr,0,nullptr,&donor.weights,&natural);
    auto second=forwardGroups(src,{ids},true,progress("Fixed-offset router"),{TokenArm::Original,TokenArm::WrapperPrefix,TokenArm::WrapperSpread},nullptr,offset,nullptr,&donor.weights,&adjusted,&audit);
    return routerFactorialReceipt(src,donor,ids,offset,std::move(first),std::move(second),natural[0],adjusted[0],audit[0],full,true);
}
