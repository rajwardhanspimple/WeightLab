// The source and receiver fixture were independently authored at contrasting widths.
void verifyDerivedCapsules(const QString&src,const QString&rcv,const QJsonObject&bench,const QString&tmp,QApplication&app,const QString&proof){
    const auto root=QDir(tmp);const auto a=hashFile(src),b=hashFile(rcv);QString first;
    for(int p:{0,1}){const QString out=root.filePath(QString("derived-bank-%1.moex").arg(p));auto receipt=exportProjectedExpert(src,rcv,p,out,a,b);const auto m=loadModel(out);assertTest(m.derivedOperator&&!m.verifiedArchive&&!m.editableCheckpoint()&&!m.canProbe()&&m.tensors.size()==3&&m.archiveManifest["canStage"]==false,"Derived capsule separate from source/protected target");
        assertTest(receipt==verifyProjectedExpert(out,src,rcv)&&receipt["fileSHA256"]==hashFile(out),"Exact original-pair proof");auto standalone=probeProjectedExpert(out);const auto rows=standalone["vectors"].toArray(),old=bench["vectors"].toArray();assertTest(rows.size()==old.size()&&standalone["originalPairReplay"]==false,"Standalone probe scope");
        for(int n=0;n<rows.size();n++){assertTest(rows[n].toObject()["output"]==old[n].toObject()["coordinates"].toObject()[p?"oddCrop":"evenCrop"],"Stored operator and ephemeral forward match every coordinate");}
        if(!p)first=out;
        MainWindow w;assertTest(w.openModel(out,false)&&w.model()->derivedOperator,"Open derived in actual inspector");w.resize(900,550);w.show();app.processEvents();bool badge=false;for(auto*e:w.findChildren<QLabel*>())if(e->text()=="DERIVED EXPERT · V3")badge=true;assertTest(badge&&w.grab().save(QDir(proof).filePath(QString("derived-operator-%1.png").arg(p))),"Native inspect labels/selection for v3");
    }
    auto refused=[&](const std::function<void()>&f){try{f();return false;}catch(const std::exception&){return true;}};
    assertTest(refused([&]{verifyProjectedExpert(first,rcv,src);})&&refused([&]{probeExpert(first);})&&refused([&]{bridgeExpert(first,root.filePath("wrong.safetensors"));})&&refused([&]{compareCoordinateProjection(first,rcv);}),"Wrong original pair and v2-only operations reject v3");
    const QString already=root.filePath("already.moex"),tooLate=root.filePath("late-derived.moex"),canceled=root.filePath("canceled-derived.moex");putNew(already,"keep");
    assertTest(refused([&]{exportProjectedExpert(src,rcv,0,already);})&&hashFile(already)==QString::fromLatin1(QCryptographicHash::hash("keep",QCryptographicHash::Sha256).toHex()),"Existing destination preserved");
    assertTest(refused([&]{exportProjectedExpert(src,rcv,1,canceled,{}, {},[](const QString&s,U64,U64){return !s.startsWith("Writing derived");});})&&!QFileInfo::exists(canceled),"Cancellation during write returns no output");
    assertTest(refused([&]{exportProjectedExpert(src,rcv,1,tooLate,{}, {},[&](const QString&s,U64,U64){if(s=="Committing new projected expert"&&!QFileInfo::exists(tooLate))putNew(tooLate,"late");return true;});})&&hashFile(tooLate)==QString::fromLatin1(QCryptographicHash::hash("late",QCryptographicHash::Sha256).toHex()),"Late destination collision preserved");
    assertTest(root.entryList({".weightlab-projected-*"},QDir::Files|QDir::Hidden).isEmpty()&&a==hashFile(src)&&b==hashFile(rcv),"No staged files or changed parents");
}
