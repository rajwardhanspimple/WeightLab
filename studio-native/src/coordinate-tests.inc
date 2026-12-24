void verifyCoordinateProjection(QApplication&app,const QDir&fixtures,const QString&tmp,const QString&proof){
    auto write=[&](QString name,bool big,QString dtype){int h=big?6:3,f=big?8:4;auto b=readBinding(fixtures.filePath("small.binding.json"));auto m=b.source;m["checkpoint"]="synthetic/coordinate-"+name;m["revision"]="authored-index-control-v1";m["hidden"]=h;m["intermediate"]=f;m["precision"]=dtype;
        QJsonObject header;QByteArray bytes;auto tensor=[&](QString key,QString dt,int rows,int cols,QByteArray a){int start=bytes.size();bytes+=a;header[key]=QJsonObject{{"dtype",dt},{"shape",QJsonArray{rows,cols}},{"data_offsets",QJsonArray{start,bytes.size()}}};};
        tensor("model.layers.0.mlp.gate.weight","F32",6,h,QByteArray(6*h*4,0));
        QStringList roles{"gate","up","down"};for(int e=0;e<6;e++)for(int role=0;role<3;role++){int rows=role==2?h:f,cols=role==2?f:h;QByteArray raw;
            for(int r=0;r<rows;r++)for(int c=0;c<cols;c++){int j=role==2?r:c,i=role==2?c:r;bool odd=big&&(j%2);int k=big?j/2:j;
                double w=((role+1)*3+(k+1)*5+(i+1)*7+e)/32.;if(odd)w=(k+i+role+2)/16.;else if(big&&i>=4)w=0.;raw+=numerical_oracle::encode(w,dtype);}
            tensor(QString("model.layers.0.mlp.experts.%1.%2_proj.weight").arg(e).arg(roles[role]),dtype,rows,cols,raw);}
        auto desc=QJsonDocument(header).toJson(QJsonDocument::Compact);QByteArray prefix(8,0);qToLittleEndian<quint64>(desc.size(),reinterpret_cast<uchar*>(prefix.data()));
        QString file=QDir(tmp).filePath("coords-"+name+".safetensors"),binding=file+".json",archive=file+".moex";putNew(file,prefix+desc+bytes);m["sha256"]=hashFile(file);putNew(binding,QJsonDocument(m).toJson());exportExpertMoex(loadModel(file),readBinding(binding),0,archive);return archive;};
    auto source=write("wide",true,"BF16"),target=write("small",false,"F32");auto sa=hashFile(source),ta=hashFile(target);
    auto result=compareCoordinateProjection(source,target);auto rows=result["vectors"].toArray();assertTest(rows.size()==4&&result["canStage"]==false&&result["training"]==false,"Projection isolated-only contract");
    for(int q=0;q<4;q++){auto row=rows[q].toObject(),v=row["coordinates"].toObject();assertTest(v["evenFull"]==v["receiver"]&&v["evenCrop"]==v["receiver"],"Manufactured isometric even bank plus inert padding equals receiver");if(q==1)assertTest(v["oddCrop"]!=v["evenCrop"]&&v["oddFull"]!=v["oddCrop"],"Distinct independently declared hidden bank and FFN crop matter");if(q==0)assertTest(row["deltas"].toObject()["evenCropVsFull"].toObject()["relativeL2"].isNull(),"Zero-reference ratio is unavailable");}
    assertTest(hashFile(source)==sa&&hashFile(target)==ta,"Projection study writes neither archive");int refused=0;
    try{compareCoordinateProjection(target,source);}catch(...){++refused;}try{compareCoordinateProjection(source,source);}catch(...){++refused;}try{compareCoordinateProjection(source,target,{},QString(64,'0'));}catch(...){++refused;}try{compareCoordinateProjection(source,target,{}, {},[](const QString&,U64,U64){return false;});}catch(...){++refused;}assertTest(refused==4,"Invalid shape/source/cancel refusals");
    verifyDerivedCapsules(source,target,result,tmp,app,proof);
    bool checked=false;QTimer::singleShot(120,[&](){auto*d=qobject_cast<QDialog*>(QApplication::activeModalWidget());if(!d)return;QComboBox*side=nullptr;QSpinBox*axis=nullptr;QLabel*value=nullptr;QWidget*chart=nullptr;QPushButton*copy=nullptr;
        for(auto*c:d->findChildren<QComboBox*>())if(c->accessibleName()=="Source hidden coordinate bank")side=c;
        for(auto*c:d->findChildren<QSpinBox*>())if(c->accessibleName()=="Projected receiver coordinate")axis=c;
        for(auto*c:d->findChildren<QLabel*>())if(c->accessibleName()=="Measured receiver and mapped outputs")value=c;
        for(auto*c:d->findChildren<QWidget*>())if(c->accessibleName()=="Declared coordinate map and shared-scale outputs")chart=c;
        for(auto*c:d->findChildren<QPushButton*>())if(c->text()=="Copy receipt JSON")copy=c;
        if(side&&axis&&value&&chart&&copy){side->setFocus();QKeyEvent key(QEvent::KeyPress,Qt::Key_Down,Qt::NoModifier);QApplication::sendEvent(side,&key);axis->setValue(2);app.processEvents();copy->click();
            checked=side->currentIndex()==1&&value->text().contains("Source 5")&&chart->accessibleDescription().contains("coordinate 5")&&QJsonDocument::fromJson(QApplication::clipboard()->text().toUtf8()).object()==result&&d->grab().save(QDir(proof).filePath("coordinate-bench.png"));}d->accept();});
    showCoordinateProjection(result);assertTest(checked,"Actual projection map/selection/clipboard proof");
}
