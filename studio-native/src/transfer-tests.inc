// Native synthetic interoperability: exact bytes, protected ranges, source and router.
void verifyTransfer(const QDir&fd,const QString&tmpPath,const QString&proof){
    QDir td(tmpPath);auto src=fd.filePath("small.safetensors"),moex=fd.filePath("small-e0.moex");
    const auto b=readBinding(fd.filePath("small.binding.json")),rb=readBinding(fd.filePath("repacked.binding.json"));
    auto same=transferExpert(moex,src,b,1);assertTest(same.allowed&&same.from==0&&same.to==1&&same.ranges.size()==3&&same.output.isEmpty(),"read-only transfer plan");
    auto writeReceipt=[&](QString name,const TransferPlan&plan){QFile f(QDir(proof).filePath(name));assertTest(f.open(QIODevice::WriteOnly|QIODevice::Truncate)&&f.write(QJsonDocument(plan.json()).toJson())>0,"write synthetic proof receipt");};
    writeReceipt("split-plan.json",same);
    const auto original=readBytes(src);auto originalArchive=readBytes(moex);
    assertTest(same.plannedBytes==3*6*8*4&&same.protectedBytes+same.plannedBytes==quint64(original.size()),"precise protected-byte accounting");
    TransferReview review(same,"small-e0.moex","small.safetensors");review.show();QApplication::processEvents();
    auto*allow=review.findChild<QPushButton*>("stageTransfer");assertTest(allow&&allow->isEnabled()&&allow->isVisible(),"allowed plan exposes native stage control");
    assertTest(review.grab().save(QDir(proof).filePath("15-transfer-review.png")),"capture native transfer review");review.close();
    auto out=td.filePath("transfer-copy.safetensors");
    auto result=transferExpert(moex,src,b,1,out,same.manifest);
    auto om=loadModel(src);QByteArray expected=original;QMap<QString,Tensor> byName;for(const auto&t:om.tensors)byName[t.name]=t;
    for(const QString&role:QStringList{"gate_proj","up_proj","down_proj"}){
        QString prefix="model.layers.0.mlp.experts.";auto donor=byName.value(prefix+"0."+role+".weight"),recipient=byName.value(prefix+"1."+role+".weight");
        assertTest(donor.bytes==192&&recipient.bytes==donor.bytes,"independent fixture mapping");
        expected.replace(int(recipient.offset),int(recipient.bytes),original.mid(int(donor.offset),int(donor.bytes)));
    }
    assertTest(original!=expected&&readBytes(out)==expected&&hashFile(out)==result.outputSha,"full output byte oracle and receipt, including untouched router");
    assertTest(readBytes(src)==original&&readBytes(moex)==originalArchive,"both originals unchanged");
    const QString sameSlot=td.filePath("transfer-identity.safetensors");auto identity=transferExpert(moex,src,b,0,sameSlot,same.manifest);
    assertTest(identity.outputSha==b.sha&&readBytes(sameSlot)==original,"identity transfer is bit-identical");
    QString rep=fd.filePath("repacked.safetensors");auto rp=transferExpert(moex,rep,rb,2);
    assertTest(rp.allowed&&rp.verdict=="Witnessed repack","declared derivative with source witness");
    QString routed=td.filePath("transfer-stacked.safetensors");auto sr=transferExpert(moex,rep,rb,2,routed,rp.manifest);
    auto repModel=loadModel(rep);QByteArray repOriginal=readBytes(rep),repExpected=repOriginal;for(const auto&t:repModel.tensors)if(t.name.contains(".experts.")){
        assertTest(t.shape.first()==6,"known original stacked expert count");int stride=int(t.bytes/6);repExpected.replace(int(t.offset)+2*stride,stride,repOriginal.mid(int(t.offset),stride));
    }
    writeReceipt("stacked-plan.json",rp);writeReceipt("stacked-receipt.json",sr);
    auto rebound=rb;rebound.sha=sr.outputSha;rebound.source["sha256"]=rebound.sha;
    const auto roundPath=td.filePath("reextracted.moex");
    const auto round=exportExpertMoex(loadModel(routed),rebound,2,roundPath);
    auto reloaded=loadModel(round.path);assertTest(reloaded.verifiedArchive&&reloaded.tensors.size()==sr.ranges.size(),"re-export from copied model verifies");
    QMap<QString,QString> donors;for(auto q:loadModel(moex).archiveManifest["chunks"].toArray()){auto obj=q.toObject();donors[obj["role"].toString()]=obj["sha256"].toString();}
    for(auto q:reloaded.archiveManifest["chunks"].toArray()){auto obj=q.toObject();assertTest(donors.value(obj["role"].toString())==obj["sha256"].toString(),"round-trip expert byte identity");}
    assertTest(repExpected!=repOriginal&&readBytes(routed)==repExpected&&sr.outputSha==hashFile(routed),"stacked conversion byte-for-byte oracle");
    auto db=readBinding(fd.filePath("derived.binding.json"));auto deriv=fd.filePath("derived.safetensors");
    auto numeric=transferExpert(moex,deriv,db,2);
    assertTest(numeric.allowed&&numeric.verdict=="Witnessed numeric conversion"&&numeric.plannedBytes==288&&numeric.ranges.size()==3,"original F32 archive into witnessed BF16 derivative");
    assertTest(numeric.sourcePrecision=="F32"&&numeric.targetPrecision=="BF16"&&numeric.maxAbsError>0&&numeric.roundedScalars>0,"numeric precision disclosed with actual rounding error");
    const auto immutable=readBytes(deriv);auto numericExpected=immutable;const auto dm=loadModel(deriv);
    // Independent oracle: clone the fixture's native BF16 source slot, whose
    // archived F32 values were generated and rounded separately in the original fixture.
    for(const auto&t:dm.tensors)if(t.name.contains(".experts.")){
        assertTest(t.dtype=="BF16"&&t.shape.first()==6,"upstream native BF16 slot layout");
        const int stride=int(t.bytes/6);numericExpected.replace(int(t.offset)+2*stride,stride,immutable.mid(int(t.offset),stride));}
    const auto numOut=td.filePath("converted-bf16.safetensors");
    auto nc=transferExpert(moex,deriv,db,2,numOut,numeric.manifest);
    assertTest(numericExpected!=immutable&&readBytes(numOut)==numericExpected&&readBytes(deriv)==immutable&&hashFile(numOut)==nc.outputSha,"full numeric output oracle, untouched header, router and other tensor bytes");
    writeReceipt("numeric-plan.json",numeric);writeReceipt("numeric-receipt.json",nc);
    TransferReview converted(numeric,"small-e0.moex","derived.safetensors");converted.show();QApplication::processEvents();
    auto*numericStage=converted.findChild<QPushButton*>("stageTransfer");assertTest(numericStage&&numericStage->isEnabled(),"supported numeric plan exposes guarded stage control");
    assertTest(converted.grab().save(QDir(proof).filePath("19-numeric-transfer.png")),"capture native numeric transfer");converted.close();
    auto wrong=b;wrong.source["basisSha256"]=QString(64,'a');auto why=transferExpert(moex,src,wrong,1);
    assertTest(!why.allowed&&why.differences.contains("basisSha256"),"same shape does not establish equal basis");
    TransferReview denial(why,"small-e0.moex","unrelated.safetensors");denial.show();QApplication::processEvents();
    auto*denied=denial.findChild<QPushButton*>("stageTransfer");assertTest(denied&&!denied->isEnabled(),"blocked preview cannot stage");denial.close();
    assertTest(!transferExpert(moex,src,b,99).allowed,"missing target expert refused");
    bool refused=false;try{transferExpert(moex,src,b,1,out,same.manifest);}catch(...){refused=true;}
    assertTest(refused&&readBytes(out)==expected,"never overwrite previous output");
    auto changedWitness=td.filePath("wrong-witness.safetensors");auto rw=repOriginal;
    for(const auto&t:repModel.tensors){if(t.name.contains(".experts.")){rw[int(t.offset)]=char(rw.at(int(t.offset))^1);break;}}
    putNew(changedWitness,rw);auto falseLineage=rb;falseLineage.sha=hashFile(changedWitness);falseLineage.source["sha256"]=falseLineage.sha;
    auto deniedWitness=transferExpert(moex,changedWitness,falseLineage,2);
    assertTest(!deniedWitness.allowed&&deniedWitness.reason.contains("source slot"),"metadata alone cannot vouch for origin");
    auto canceled=td.filePath("cancel-transfer.safetensors");refused=false;try{transferExpert(moex,src,b,1,canceled,same.manifest,[](const QString&stage,U64,U64){return stage!="Staging expert projection";});}catch(...){refused=true;}
    assertTest(refused&&!QFileInfo::exists(canceled)&&td.entryList({"*.weightlab-transfer-*"},QDir::Files|QDir::Hidden).isEmpty(),"cancellation leaves no partial output");
    refused=false;try{transferExpert(moex,src,b,1,canceled,QString(64,'d'));}catch(...){refused=true;}
    assertTest(refused&&!QFileInfo::exists(canceled),"changed plan identity refused before write");
    auto clash=td.filePath("transfer-arrival.safetensors");refused=false;
    try{transferExpert(moex,src,b,1,clash,same.manifest,[&](const QString&phase,U64,U64){
        if(phase=="Committing new checkpoint"){putNew(clash,"existing producer");}return true;});}catch(...){refused=true;}
    assertTest(refused&&readBytes(clash)=="existing producer","competing destination retained");
}
