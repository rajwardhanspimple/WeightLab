void verifyShardCutaway(QApplication&app,const QDir&fixture,const QString&proof){
    const auto wrong=fixture.filePath("small.safetensors");bool bad=false;try{olmoeCoverage(wrong,wrong,wrong);}catch(const Error&){bad=true;}assertTest(bad,"Unverified compact source refused by public shard cutaway entry");
    QJsonArray layers;for(int l=0;l<16;l++){QJsonArray units;for(int e=0;e<64;e++){QJsonArray roles;int count=0;for(int k=0;k<3;k++){bool here=l>=12||(l==11&&(e>41||(e==41&&k==2)));count+=here;auto role=QStringList{"gate","up","down"}[k];QJsonValue no(QJsonValue::Null);roles<<QJsonObject{{"tensor",QString("synthetic.L%1.E%2.%3").arg(l).arg(e).arg(role)},{"role",role},{"shard",here?"synthetic-03":"synthetic-02"},{"presentInVerifiedShard",here},{"dtype",here?QJsonValue("BF16"):no},{"shape",here?QJsonValue(QJsonArray{6,4}):no},{"offset",here?QJsonValue("1234"):no},{"endExclusive",here?QJsonValue("1282"):no}};}
        units<<QJsonObject{{"slot",e},{"physicalRoles",count},{"projections",roles}};}
        layers<<QJsonObject{{"layer",l},{"experts",units},{"completeExperts",l>=12?64:l==11?22:0},{"router",QJsonObject{{"presentInVerifiedShard",l>=12}}}};}
    QJsonObject r{{"schema","weightlab.olmoe-shard-coverage/1"},{"completeCheckpointVerified",false},{"physicalProjectionNames",835},{"indexedProjectionNames",3072},{"verifiedShardSHA256","synthetic-control-only"},{"layers",layers}};
    bool checked=false;QString focused;QTimer::singleShot(70,[&](){auto*d=qobject_cast<QDialog*>(QApplication::activeModalWidget());if(!d)return;QWidget*chart=nullptr;QComboBox*role=nullptr;QPushButton*source=nullptr,*copy=nullptr;QSpinBox*l=nullptr,*e=nullptr;QLabel*badge=nullptr;
        for(auto*w:d->findChildren<QWidget*>())if(w->accessibleName()=="Physical shard coverage shelf")chart=w;
        for(auto*w:d->findChildren<QComboBox*>())if(w->accessibleName()=="Physical projection role")role=w;
        for(auto*w:d->findChildren<QPushButton*>()){if(w->text()=="Show tensor")source=w;if(w->text()=="Copy slot")copy=w;}
        for(auto*w:d->findChildren<QSpinBox*>()){if(w->accessibleName()=="Shard cutaway layer")l=w;if(w->accessibleName()=="Shard cutaway expert")e=w;}
        for(auto*w:d->findChildren<QLabel*>())if(w->accessibleName()=="Selected physical residency")badge=w;
        if(!chart||!source||!copy||!role||!l||!e||!badge){d->reject();return;}
        bool yes=source->isEnabled()&&l->value()==11&&e->value()==41&&role->currentIndex()==2&&badge->text().contains("1 of 3");
        role->setCurrentIndex(0);copy->click();auto item=QJsonDocument::fromJson(app.clipboard()->text().toUtf8()).object();yes&=!source->isEnabled()&&badge->text().contains("INDEX ONLY")&&item["projection"].toObject()["offset"].isNull();
        chart->setFocus();QKeyEvent down(QEvent::KeyPress,Qt::Key_Down,Qt::NoModifier);app.sendEvent(chart,&down);QKeyEvent next(QEvent::KeyPress,Qt::Key_PageDown,Qt::NoModifier);app.sendEvent(chart,&next);app.processEvents();
        yes&=source->isEnabled()&&l->value()==12&&e->value()==57&&chart->accessibleDescription().contains("48–63")&&d->rect().contains(QRect(copy->mapTo(d,{}),copy->size()));checked=yes&&d->grab().save(QDir(proof).filePath("olmoe-shard-cutaway.png"));source->click();});
    showOlmoeCoverage(r,[&](const QString&n){focused=n;});assertTest(checked&&focused=="synthetic.L12.E57.gate","Real native cutaway: partial and index-only role, keyboard bank, source focus and copy");
}
