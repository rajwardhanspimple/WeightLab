void verifyKimiCapsuleCompactReceipt(QApplication&app,const QString&proof){
    // Synthetic long-field geometry only; no fake source acceptance or uploaded bytes.
    QJsonArray chunks;for(int i=0;i<6;++i){const QString name=QString("w%1.weight_%2").arg(i/2+1).arg(i%2?"scale":"packed");chunks<<QJsonObject{{"name",name},{"storedShape",QJsonArray{3072,i%2?112:1792}},{"sourceBegin",QString::number(U64(1268562960)+i*1500000)},{"sourceEndExclusive",QString::number(U64(1270062960)+i*1500000)},{"length",1500000},{"sha256",QString(64,'f')}};}
    auto r=QJsonObject{{"synthetic",true},{"fileSHA256",QString(64,'a')},{"localOriginalReplay",false},{"manifest",QJsonObject{{"chunks",chunks}}}};
    bool checked=false;QTimer::singleShot(100,&app,[&]{auto*d=qobject_cast<QDialog*>(app.activeModalWidget());if(!d)return;d->resize(380,256);app.processEvents();QScrollArea*sc=nullptr;QTableWidget*table=nullptr;QLabel*range=nullptr,*digest=nullptr;QPushButton*copy=nullptr;
        for(auto*w:d->findChildren<QScrollArea*>())if(w->accessibleName()=="Kimi capsule receipt scroll viewport")sc=w;
        for(auto*w:d->findChildren<QTableWidget*>())if(w->accessibleName()=="MOEX v4 original plane ranges")table=w;
        for(auto*w:d->findChildren<QLabel*>()){if(w->accessibleName()=="Selected exact original source byte interval")range=w;if(w->accessibleName()=="Complete exact v4 file digest")digest=w;}
        for(auto*b:d->findChildren<QPushButton*>())if(b->accessibleName()=="Copy full Kimi capsule receipt")copy=b;
        if(sc&&table&&range&&digest&&copy){
            table->setCurrentCell(5,0);table->scrollToItem(table->item(5,0));sc->ensureWidgetVisible(range,0,0);app.processEvents();
            const auto rect=QRect(range->mapTo(sc->viewport(),{}),range->size());const auto cell=table->visualItemRect(table->item(5,0));copy->click();
            const auto saved=d->grab().save(QDir(proof).filePath("kimi-v4-compact-range-synthetic.png"));const bool copied=QJsonDocument::fromJson(app.clipboard()->text().toUtf8()).object()==r;
            qInfo()<<"V4 compact receipt geometry"<<"dialog"<<d->size()<<"minimum"<<d->minimumSizeHint()<<"viewport"<<sc->viewport()->size()<<"body"<<sc->widget()->size()<<"hscroll"<<sc->horizontalScrollBar()->value()<<sc->horizontalScrollBar()->maximum()<<"range"<<rect<<"table viewport"<<table->viewport()->size()<<"last cell"<<cell<<"copied"<<copied<<"proof"<<saved;
            checked=d->width()==380&&sc->widget()->width()<=sc->viewport()->width()&&sc->horizontalScrollBar()->value()==0&&rect.left()>=0&&rect.right()<sc->viewport()->width()&&sc->viewport()->rect().contains(rect)&&cell.left()>=0&&cell.right()<table->viewport()->width()&&table->item(5,0)->toolTip()=="w3.weight_scale"&&digest->accessibleDescription()==QString(64,'a')&&sc->horizontalScrollBar()->maximum()==0&&copied&&saved;}
        d->reject();
    });showKimiCapsuleReceipt(r);assertTest(checked,"V4 compact scrolled exact range, first-column containment and complete receipt clipboard");
}
