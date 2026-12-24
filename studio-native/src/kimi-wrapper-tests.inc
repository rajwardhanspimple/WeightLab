void verifyKimiWrapperView(QApplication&app,const QString&proof){
    QJsonArray chunks;for(int i=0;i<9;++i)chunks<<QJsonObject{{"name",QString("Manufactured test chunk %1").arg(i)},{"dtype","BF16"},{"shape",QJsonArray{4,2}},{"derivation","layout only"},{"length",16},{"offset",16*i},{"sha256",QString(64,'a')}};
    const auto r=QJsonObject{{"synthetic",true},{"externalWidth",4},{"manifest",QJsonObject{{"map",QJsonObject{{"kind","prefix"}}},{"chunks",chunks}}},{"fileSHA256",QString(64,'b')},{"gatheredAdapterBytes",48},{"originalExpertBytes",96},{"localOriginalAdapterReplay",false}};
    bool ok=false;QTimer::singleShot(100,&app,[&]{auto*d=qobject_cast<QDialog*>(app.activeModalWidget());if(!d)return;d->resize(380,256);app.processEvents();QScrollArea*sc=d->findChild<QScrollArea*>();QComboBox*sel=nullptr;QPushButton*copy=nullptr;QLabel*detail=nullptr;
        for(auto*w:d->findChildren<QComboBox*>())if(w->accessibleName()=="Select one of nine wrapper chunks")sel=w;
        for(auto*w:d->findChildren<QPushButton*>())if(w->accessibleName()=="Copy complete Kimi wrapper receipt")copy=w;
        for(auto*w:d->findChildren<QLabel*>())if(w->accessibleName()=="Exact selected wrapper chunk metadata")detail=w;
        if(sc&&sel&&copy&&detail){sel->setCurrentIndex(8);app.processEvents();sc->ensureWidgetVisible(detail,0,0);app.processEvents();const auto rr=QRect(detail->mapTo(sc->viewport(),{}),detail->size());copy->click();ok=sc->widget()->width()==sc->viewport()->width()&&sc->horizontalScrollBar()->maximum()==0&&rr.left()>=0&&rr.right()<sc->viewport()->width()&&detail->text().contains("relative offset 128")&&sel->accessibleDescription()=="Manufactured test chunk 8"&&QJsonDocument::fromJson(app.clipboard()->text().toUtf8()).object()==r&&d->grab().save(QDir(proof).filePath("kimi-wrapper-synthetic.png"));}d->reject();});
    showKimiWrapperReceipt(r);assertTest(ok,"Manufactured compact v5 receipt, ninth item, complete copy and horizontal containment");
}
