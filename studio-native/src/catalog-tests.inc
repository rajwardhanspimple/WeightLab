void verifyCatalog(QApplication&app,const QString&tmp,const QString&proof){
    QJsonObject weights;for(int i=0;i<125;++i)weights[QString("model.layers.17.mlp.experts.%1.gate_proj.weight").arg(i)]="example-00002.safetensors";
    const QString target="model.layers.17.mlp.experts.72.gate_proj.weight_scale";weights[target]="example-00002.safetensors";
    weights["encoder.block.17.layer.1.mlp.router.classifier.weight"]="example-00001.safetensors";
    const QString path=QDir(tmp).filePath("directory-only.json");putNew(path,QJsonDocument(QJsonObject{{"metadata",QJsonObject{{"total_size",9000}}},{"weight_map",weights}}).toJson());
    auto catalog=readCatalog(path);auto info=catalogSummary(catalog,target);assertTest(!QFileInfo::exists(QDir(tmp).filePath("example-00002.safetensors"))&&catalog.entries.size()==127&&catalog.shards.size()==2&&catalog.groups.size()==2&&catalog.largestCell==126,"catalog opens no shard and separates scopes");
    auto sel=info["selection"].toObject();assertTest(info["weightsRead"]==false&&info["indexDeclaredBytes"]=="9000"&&sel["nameDerivedExpert"]==72&&sel["nameDerivedRole"]=="Scale","explicit sidecar slot/category, unknown weight values");
    bool denied=false;try{readCatalog(path,[](const QString&,U64,U64){return false;});}catch(const Error&){denied=true;}assertTest(denied,"catalog classification cancellable");
    int tag=0;auto bad=[&](QByteArray text){QString p=QDir(tmp).filePath(QString("invalid-index-%1.json").arg(++tag));putNew(p,text);try{readCatalog(p);return false;}catch(const Error&){return true;}};
    assertTest(bad(R"({"weight_map":{"a":"x.safetensors","\u0061":"y.safetensors"}})")&&bad(R"({"weight_map":{"a":"../x.safetensors"}})")&&bad(R"({"weight_map":{"a":"x.safetensors",}})")&&bad(R"({"metadata":{"total_size":-1},"weight_map":{"a":"x.safetensors"}})"),"duplicate, path, trailing comma and declared size refused");
    verifyFinder(app,catalog,target,proof);
    bool seen=false;QTimer::singleShot(0,&app,[&]{auto*d=qobject_cast<QDialog*>(QApplication::activeModalWidget());if(!d)return;auto*q=d->findChild<QLineEdit*>();auto*l=d->findChild<QListWidget*>();if(!q||!l){d->reject();return;}
        q->setText(target);for(auto*b:d->findChildren<QPushButton*>())if(b->text()=="Locate")b->click();for(auto*b:d->findChildren<QPushButton*>())if(b->text()=="Copy membership")b->click();
        auto cp=QJsonDocument::fromJson(QApplication::clipboard()->text().toUtf8()).object();bool nav=false;for(auto*b:d->findChildren<QPushButton*>())if(b->accessibleName()=="Previous catalog name page"&&b->isEnabled()){b->click();nav=true;break;}
        seen=cp["tensor"]==target&&cp["shard"]=="example-00002.safetensors"&&nav&&l->count()==48&&d->grab().save(QDir(proof).filePath("28-catalog-membership.png"));d->reject();});showCatalog(catalog);assertTest(seen,"actual catalog lookup, copy exact attribution, per-cell paging and 3D capture");
}
