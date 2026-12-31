void verifyMaterialization(const QString&index,const QString&original,const QString&tmp){
    QDir d(tmp);auto set=loadModel(index);const auto out=d.filePath("materialized.safetensors");auto r=materializeSet(set,out);
    assertTest(r["outputSHA256"]==hashFile(out)&&r["sourceShards"].toArray().size()==2,"materialization receipt and source count");
    auto old=loadModel(original),fresh=loadModel(out);const auto bytes=readBytes(original),copy=readBytes(out);
    assertTest(fresh.tensors.size()==old.tensors.size()&&fresh.storageBytes==old.storageBytes,"materialized single-file total matches");
    QMap<QString,Tensor> expected;for(const auto&t:old.tensors)expected.insert(t.name,t);
    for(const auto&t:fresh.tensors){assertTest(expected.contains(t.name),"output tensor exists in reference");auto from=expected[t.name];
        assertTest(from.shape==t.shape&&from.dtype==t.dtype&&from.bytes==t.bytes&&copy.mid(int(t.offset),int(t.bytes))==bytes.mid(int(from.offset),int(from.bytes)),"all materialized bytes and tensor contracts match original");}
    auto reject=[&](const Model&m,const QString&p,const Progress&pg={}){try{(void)materializeSet(m,p,pg);return false;}catch(const Error&){return true;}};
    bool ran=false;assertTest(reject(set,out,[&](const QString&,U64,U64){ran=true;return true;})&&!ran&&readBytes(out)==copy,"existing output refused before I/O");
    auto cancel=d.filePath("canceled-materialization.safetensors");assertTest(reject(set,cancel,[](const QString&s,U64,U64){return !s.startsWith("Copying shard");})&&!QFileInfo::exists(cancel),"cancel during payload copy cleans stage");
    auto late=d.filePath("racing-materialization.safetensors");assertTest(reject(set,late,[&](const QString&s,U64,U64){if(s=="Committing new single file")putNew(late,"other output");return true;})&&readBytes(late)=="other output","late arrival survives staged single-file commit");
    // Test a same-length mutation on our private synthetic shard, restoring it for later tests.
    auto p=set.shards[0].path;const auto initial=readBytes(p);
    QDateTime origTime=QFileInfo(p).lastModified();
    QString corrupt=d.filePath("changed-materialization.safetensors");bool changed=false;
    assertTest(reject(set,corrupt,[&](const QString&s,U64,U64){
        if(!changed&&s=="Rechecking index"){QFile f(p);assertTest(f.open(QIODevice::ReadWrite)&&f.seek(initial.size()-1),"open change test");char c=char(initial.back()^1);assertTest(f.write(&c,1)==1&&f.flush(),"change one synthetic byte");f.setFileTime(origTime.addSecs(2),QFileDevice::FileModificationTime);changed=true;}return true;})
        &&changed&&!QFileInfo::exists(corrupt),"changed shard cannot commit");
    {QFile f(p);assertTest(f.open(QIODevice::ReadWrite)&&f.seek(initial.size()-1)&&f.write(initial.right(1))==1&&f.flush(),"restore private fixture");f.setFileTime(origTime,QFileDevice::FileModificationTime);}
    assertTest(readBytes(p)==initial&&d.entryList({".weightlab-materialize-*"},QDir::Files|QDir::Hidden).isEmpty(),"stages cleaned and synthetic shard restored");
}
void verifyMaterializeReview(MainWindow&w,QApplication&a,const QString&proof){
    QPushButton*combine=nullptr;for(auto*b:w.findChildren<QPushButton*>())if(b->accessibleName()=="Combine local shard set into a new checkpoint")combine=b;
    assertTest(combine&&combine->isVisible(),"shard materialization action discovered");
    bool ok=false;QTimer::singleShot(0,&a,[&]{auto*d=qobject_cast<QMessageBox*>(QApplication::activeModalWidget());if(!d)return;
        ok=d->text().contains("19 tensors")&&d->informativeText().contains("No identity")&&d->grab().save(QDir(proof).filePath("24-combine-shards-review.png"));d->reject();});combine->click();assertTest(ok,"actual materialize review and cancel");
}
